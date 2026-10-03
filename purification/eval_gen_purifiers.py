"""
Evaluate MLM-local, score/energy refine, and flow on BMOP pairs.
Uses CausalOpcodeLM.per_position_nll + optional localize() ensemble.

  python -u eval_gen_purifiers.py --config configs/inference_config.yaml \
      --method mlm_local --topk 0.15 --limit 500
  python -u eval_gen_purifiers.py --config configs/inference_config.yaml \
      --method score_refine --topk 0.15 --score-steps 3 --limit 500
  python -u eval_gen_purifiers.py --config configs/inference_config.yaml \
      --method flow --flow-steps 20 --limit 500
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import Vocab, build_datasets, LABEL2ID
from inference import build_classifier, load_model_weights
from models_mlm import OpcodeMLM
from models_flow import OpcodeFlowPurifier
from models_score import score_refine
from models_localizer import CausalOpcodeLM, localize


def encode_ids(vocab: Vocab, mnemonics, max_len: int, device) -> torch.Tensor:
    if mnemonics and isinstance(mnemonics[0], int):
        ids = list(mnemonics)[:max_len]
        ids += [vocab.pad_id] * (max_len - len(ids))
    else:
        ids = vocab.encode(mnemonics, max_len)
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def classify(clf, ids):
    clf.eval()
    with torch.no_grad():
        out = clf(ids)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() == 1:
            out = out.unsqueeze(0)
        pred = int(out.argmax(-1).item())
        conf = float(torch.softmax(out, dim=-1).max().item())
    return pred, conf


def load_pairs_like_inference(cfg, limit: int):
    """
    Mirror inference pairing: clean HF category + perturbed HF/local.
    Falls back to importing helpers from inference if present.
    """
    try:
        from inference import build_side_data_cfg, pair_samples
        # if your inference has different names, adjust here
    except ImportError:
        pair_samples = None

    # Minimal path: use inference main's data path via subprocess-free reimplementation
    from data import load_samples, resolve_manifest_paths, build_opcode_sources

    data = cfg.data
    max_len = int(data.max_seq_len)
    vocab = Vocab(data.vocab_path)

    # Clean
    clean_cfg = copy.deepcopy(data)
    if hasattr(clean_cfg, "get"):
        pass
    # Build datasets with force test — reuse build_datasets after patching splits
    d = load_config.__globals__  # noqa — keep simple:

    # Preferred: call inference internals
    import inference as inf

    # Reconstruct the same way inference does when possible
    device = resolve_device(getattr(cfg, "device", "cuda"))
    # Load both sides via build_datasets with test_split=1 by mutating cfg copies
    clean_data = copy.deepcopy(cfg.data)
    # Many configs use clean_hf_category / perturbed_hf_category
    if getattr(cfg.data, "use_hf_streaming", False):
        # set category for clean
        if hasattr(clean_data, "hf_opcode_categories"):
            cat = getattr(cfg.data, "clean_hf_category", None) or "normal_test"
            clean_data.hf_opcode_categories = [cat]
        clean_data.train_split = 0.0
        clean_data.val_split = 0.0
        clean_data.test_split = 1.0
        if hasattr(clean_data, "hf_manifest_files"):
            pass
        ds_c, vocab = build_datasets(clean_data)

        pert_data = copy.deepcopy(cfg.data)
        local_dir = getattr(cfg.data, "perturbed_opcode_dir", None)
        if local_dir:
            pert_data.use_hf_streaming = False
            # local dir path handling depends on your inference — load via load_samples if dirs set
        else:
            pcat = getattr(cfg.data, "perturbed_hf_category", "BMOP_test2")
            pert_data.hf_opcode_categories = [pcat]
            pert_data.train_split = 0.0
            pert_data.val_split = 0.0
            pert_data.test_split = 1.0
            ds_p, _ = build_datasets(pert_data)

        # Pair by sha256 from underlying indexed/samples
        def rows_of(ds):
            rows = getattr(ds, "samples", None) or getattr(ds, "indexed", None)
            return rows

        # For lazy: (source, label, sha); for eager: (mnem, label, sha)
        def to_map(ds):
            m = {}
            rows = rows_of(ds["test"] if isinstance(ds, dict) else ds)
            if rows is None and isinstance(ds, dict):
                rows = rows_of(ds.get("test"))
            return ds, rows

        # Simpler approach used in practice: use inference.main data loading by importing functions
        raise RuntimeError(
            "Use --pairs-from-inference-helper. "
            "Prefer running via the block at bottom that imports inference pair logic."
        )
    return [], vocab


def load_pairs_inference_style(cfg, limit: int):
    """Use the same code path as inference.py when available."""
    import inference as inf

    # Expect functions that exist in your inference.py — adapt names if needed
    if hasattr(inf, "load_paired_eval_set"):
        return inf.load_paired_eval_set(cfg, limit=limit)

    # Fallback: duplicate minimal HF pairing from your known inference logs
    from data import Vocab, build_datasets
    import copy

    vocab = Vocab(cfg.data.vocab_path)
    device = resolve_device(getattr(cfg, "device", "cuda"))

    def force_test(dc, category=None, local_dir=None):
        d = copy.deepcopy(dc)
        d.train_split = 0.0
        d.val_split = 0.0
        d.test_split = 1.0
        if local_dir:
            d.use_hf_streaming = False
            # set opcode_dirs if your schema supports it
            if not hasattr(d, "opcode_dirs"):
                setattr(d, "opcode_dirs", [local_dir])
            else:
                d.opcode_dirs = [local_dir]
            if hasattr(d, "manifest_paths") and getattr(d, "manifest_paths", None):
                pass
        elif category is not None:
            d.hf_opcode_categories = [category]
        return d

    clean_cat = getattr(cfg.data, "clean_hf_category", "normal_test")
    pert_dir = getattr(cfg.data, "perturbed_opcode_dir", None)
    pert_cat = getattr(cfg.data, "perturbed_hf_category", "BMOP_test2")

    ds_c, vocab = build_datasets(force_test(cfg.data, category=clean_cat))
    if pert_dir:
        # local attacked dir: index by scanning json names if possible
        ds_p, _ = build_datasets(force_test(cfg.data, local_dir=pert_dir))
    else:
        ds_p, _ = build_datasets(force_test(cfg.data, category=pert_cat))

    def extract(ds):
        test = ds["test"]
        rows = getattr(test, "samples", None)
        if rows is not None:
            # (mnemonics, label, sha256)
            return {sha: (mnem, lab) for mnem, lab, sha in rows}
        rows = getattr(test, "indexed", None)
        out = {}
        for src, lab, sha in rows:
            from data import _opcode_path
            path = _opcode_path(src, sha)
            with open(path) as f:
                rec = json.load(f)
            mnem = [r["mnemonic"] for r in rec if "mnemonic" in r]
            out[sha] = (mnem, lab)
        return out

    clean_m = extract(ds_c)
    pert_m = extract(ds_p)
    pairs = []
    for sha, (cm, lab) in clean_m.items():
        if sha not in pert_m:
            continue
        pm, plab = pert_m[sha]
        if plab != lab:
            continue
        pairs.append({"sha256": sha, "label": lab, "clean": cm, "perturbed": pm})
        if limit and len(pairs) >= limit:
            break
    print(f"[data] paired={len(pairs)}")
    return pairs, vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference_config.yaml")
    ap.add_argument("--method", choices=["mlm_local", "score_refine", "flow"], required=True)
    ap.add_argument("--topk", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--score-steps", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--flow-steps", type=int, default=20)
    ap.add_argument("--noise-scale", type=float, default=0.5)
    ap.add_argument("--localizer-ckpt", default="./checkpoints/localizer_best.pt")
    ap.add_argument("--mlm-ckpt", default="./checkpoints/mlm_best.pt")
    ap.add_argument("--flow-ckpt", default="./checkpoints/flow_best.pt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(getattr(cfg, "device", "cuda"))
    pairs, vocab = load_pairs_inference_style(cfg, args.limit)
    pad_id = vocab.pad_id
    max_len = int(cfg.data.max_seq_len)

    clf = build_classifier(cfg, device)

    loc = None
    mlm = None
    flow = None

    if args.method in ("mlm_local", "score_refine"):
        loc = CausalOpcodeLM(
            vocab_size=vocab.size,
            pad_id=pad_id,
            max_seq_len=max_len,
        ).to(device)
        load_model_weights(loc, args.localizer_ckpt, device)
        loc.eval()

        mask_id = vocab.tok2id.get("<MASK>")
        if mask_id is None:
            raise RuntimeError("<MASK> missing from vocab — run train_mlm.py first")
        mlm = OpcodeMLM(
            vocab_size=max(vocab.size, mask_id + 1),
            pad_id=pad_id,
            mask_id=mask_id,
            max_seq_len=max_len,
        ).to(device)
        load_model_weights(mlm, args.mlm_ckpt, device)
        mlm.eval()
    else:
        flow = OpcodeFlowPurifier(vocab_size=vocab.size, pad_id=pad_id).to(device)
        load_model_weights(flow, args.flow_ckpt, device)
        flow.eval()

    results = []
    for sample in tqdm(pairs, desc=args.method):
        true_y = int(sample["label"])
        ids = encode_ids(vocab, sample["perturbed"], max_len, device)
        pred_p, _ = classify(clf, ids)

        if args.method == "mlm_local":
            mask, _, _ = localize(ids, pad_id, lm=loc, topk_frac=args.topk, weights={"lm_nll": 1.0})
            ids_hat = mlm.fill_masked(ids, mask)
        elif args.method == "score_refine":
            mask, _, _ = localize(ids, pad_id, lm=loc, topk_frac=args.topk, weights={"lm_nll": 1.0})
            ids_hat = score_refine(
                mlm, ids, mask, steps=args.score_steps, temperature=args.temperature, sample=False
            )
        else:
            ids_hat = flow.purify(ids, n_steps=args.flow_steps, noise_scale=args.noise_scale)

        pred_h, conf_h = classify(clf, ids_hat)
        results.append({
            "true_label": true_y,
            "pred_perturbed": pred_p,
            "pred_purified": pred_h,
            "conf_purified": conf_h,
            "mask_frac": float(args.topk) if args.method != "flow" else 1.0,
        })

    out = args.out or f"logs/gen_{args.method}_topk{args.topk}.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    mal = [r for r in results if r["true_label"] == 1]
    ben = [r for r in results if r["true_label"] == 0]
    det = sum(r["pred_purified"] == 1 for r in mal) / max(len(mal), 1)
    fpr = sum(r["pred_purified"] == 1 for r in ben) / max(len(ben), 1)
    acc = sum(r["pred_purified"] == r["true_label"] for r in results) / max(len(results), 1)
    print(f"=== {args.method} === n={len(results)} det={det:.4f} fpr={fpr:.4f} acc={acc:.4f}")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()