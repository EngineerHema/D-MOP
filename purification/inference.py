"""
Inference pipeline: clean + perturbed -> classify -> purify -> classify again.

Supports:
  - HF streaming attacks (BMOP_test2)
  - Local attacks (GA / RL / random_swap) via data.perturbed_opcode_dir
  - Confidence gate: per-sample choice between purified and classifier-only

============================================================
HOW TO RUN
============================================================

# BMOP (HF) — leave perturbed_opcode_dir commented/null
python inference.py --config configs/inference_config.yaml \
  --purification-method vae_only --limit 500

# Genetic
#   set: perturbed_opcode_dir: ./black_box_attacked_datasets/GA_test
python inference.py --config configs/inference_config.yaml \
  --purification-method vae_only --limit 500

# RL
#   set: perturbed_opcode_dir: ./black_box_attacked_datasets/RL_test
python inference.py --config configs/inference_config.yaml \
  --purification-method vae_only --limit 500

============================================================
"""

import argparse
import copy
import importlib
import json
import os
import sys

import torch
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import (
    build_datasets,
    Vocab,
    OpcodeDataset,
    OpcodeDatasetLazy,
    _opcode_path,
)
from models import VAE, DiffusionPurifier
from utils import print_metrics

LABELS = {0: "benign", 1: "malicious"}
VALID_METHODS = ("vae_only", "vae_diffusion")


def load_model_weights(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[loaded] {path}")
    return model


def import_class(dotted_path):
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def add_source_dir_to_path(source_dir):
    source_dir = os.path.abspath(os.path.expanduser(source_dir))
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(
            f"classifier.source_dir={source_dir!r} does not exist"
        )
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)


def build_classifier(cfg, vocab, device):
    source_dir = cfg.classifier.get("source_dir") if hasattr(cfg.classifier, "get") \
        else getattr(cfg.classifier, "source_dir", None)
    if source_dir:
        add_source_dir_to_path(source_dir)

    cls_cfg = load_config(cfg.classifier.config_path)
    ClassifierClass = import_class(cfg.classifier.model_class)

    from config import ModelConfig
    model_section = cls_cfg.model
    model_kwargs = dict(model_section.items()) if hasattr(model_section, "items") else dict(model_section)
    model_kwargs["vocab_size"] = vocab.size
    model_cfg = ModelConfig(**model_kwargs)

    if vocab.pad_id != 0:
        raise ValueError("vocab.pad_id must be 0 for CNNLSTMClassifier")

    model = ClassifierClass(model_cfg).to(device)
    load_model_weights(model, cfg.classifier.checkpoint_path, device)
    model.eval()
    return model


def classify(classifier, token_ids):
    with torch.no_grad():
        logits = classifier(token_ids)
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
    return pred, probs


def resolve_purification_method(cfg, cli_override):
    method = cli_override or cfg.get("purification", {}).get("method", "vae_diffusion")
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    return method


def run_purification(method, vae, diffusion, ids, purify_steps):
    with torch.no_grad():
        mu, logvar = vae.encoder(ids)
        z = vae.reparameterize(mu, logvar)
        if method == "vae_diffusion":
            z = diffusion.purify(z, n_steps=purify_steps)
        recon_logits = vae.decoder(z)
        purified_ids = recon_logits.argmax(dim=-1)
    return purified_ids


def apply_confidence_gate(
    pred_perturbed, conf_perturbed,
    pred_purified, conf_purified,
    use_gate,
    mal_min_conf,
    benign_min_conf,
):
    """
    Decide final prediction per sample.
    Default = purified.
    Override to classifier-only (perturbed) when purification looks like a weak FP.
    """
    if not use_gate:
        return pred_purified, "purified"

    # Case: purification flips benign -> malicious with low confidence
    if (
        pred_purified == "malicious"
        and conf_purified < mal_min_conf
        and pred_perturbed == "benign"
        and conf_perturbed >= benign_min_conf
    ):
        return pred_perturbed, "perturbed_gate"

    # Default: trust purification
    return pred_purified, "purified"


def build_side_data_cfg(base_data_cfg, use_hf_streaming, local_dir=None, hf_category=None):
    data_cfg = copy.deepcopy(base_data_cfg)

    try:
        data_cfg["use_hf_streaming"] = use_hf_streaming
    except TypeError:
        data_cfg.use_hf_streaming = use_hf_streaming

    if use_hf_streaming:
        if not hf_category:
            raise ValueError("use_hf_streaming=true requires hf_category")
        try:
            data_cfg["hf_opcode_categories"] = [hf_category]
        except TypeError:
            data_cfg.hf_opcode_categories = [hf_category]
    else:
        if not local_dir:
            raise ValueError("use_hf_streaming=false requires local_dir")
        try:
            data_cfg["opcode_dirs"] = [local_dir]
            data_cfg["hf_opcode_categories"] = None
        except TypeError:
            data_cfg.opcode_dirs = [local_dir]
            data_cfg.hf_opcode_categories = None

        has_manifest_paths = False
        try:
            has_manifest_paths = bool(data_cfg.get("manifest_paths"))
        except Exception:
            has_manifest_paths = bool(getattr(data_cfg, "manifest_paths", None))

        if not has_manifest_paths:
            hf_manifests = None
            try:
                hf_manifests = data_cfg.get("hf_manifest_files")
            except Exception:
                hf_manifests = getattr(data_cfg, "hf_manifest_files", None)
            if hf_manifests:
                try:
                    data_cfg["manifest_paths"] = list(hf_manifests)
                except TypeError:
                    data_cfg.manifest_paths = list(hf_manifests)

    return data_cfg


def get_raw_rows(dataset):
    if isinstance(dataset, OpcodeDataset):
        rows = []
        for mnemonics, label, sha256 in dataset.samples:
            rows.append((label, sha256, (lambda m=mnemonics: m)))
        return rows

    if isinstance(dataset, OpcodeDatasetLazy):
        rows = []
        for opcode_source, label, sha256 in dataset.indexed:
            def _resolve(opcode_source=opcode_source, sha256=sha256):
                opcode_path = _opcode_path(opcode_source, sha256)
                with open(opcode_path) as f:
                    records = json.load(f)
                return [r["mnemonic"] for r in records if "mnemonic" in r]
            rows.append((label, sha256, _resolve))
        return rows

    raise TypeError(f"Unknown dataset type {type(dataset).__name__}")


def flip_counts_generic(results_subset, flipped_key, direction_key):
    n_flipped = sum(1 for r in results_subset if r[flipped_key])
    n_to_malicious = sum(1 for r in results_subset if r[direction_key] == "benign_to_malicious")
    n_to_benign = sum(1 for r in results_subset if r[direction_key] == "malicious_to_benign")
    return n_flipped, n_to_malicious, n_to_benign


def force_test_split(data_cfg):
    for key, value in (
        ("train_split", 0.0),
        ("val_split", 0.0),
        ("test_split", 1.0),
        ("split_seed", 0),
    ):
        try:
            data_cfg[key] = value
        except TypeError:
            setattr(data_cfg, key, value)
    return data_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--purification-method", choices=VALID_METHODS, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    method = resolve_purification_method(cfg, args.purification_method)
    print(f"[inference] purification method = {method}")

    # Confidence gate settings
    pur_cfg = cfg.get("purification", {})
    use_gate = bool(pur_cfg.get("use_confidence_gate", False))
    mal_min_conf = float(pur_cfg.get("gate_purified_mal_min_conf", 0.90))
    benign_min_conf = float(pur_cfg.get("gate_perturbed_benign_min_conf", 0.95))
    print(f"[gate] enabled={use_gate} mal_min={mal_min_conf} benign_min={benign_min_conf}")

    vocab = Vocab(cfg.data.vocab_path)
    use_hf_streaming = bool(cfg.data.get("use_hf_streaming", False))
    perturbed_opcode_dir = cfg.data.get("perturbed_opcode_dir", None)

    # ---------- Clean side ----------
    if use_hf_streaming:
        clean_hf_category = cfg.data.get("clean_hf_category")
        if not clean_hf_category:
            raise ValueError("need data.clean_hf_category")
        clean_opcode_dir = None
        print(f"[inference] clean source = HF category {clean_hf_category!r}")
    else:
        clean_hf_category = None
        clean_opcode_dir = cfg.data.get("clean_opcode_dir") or (
            cfg.data.opcode_dirs[0] if cfg.data.get("opcode_dirs") else None
        )
        print(f"[inference] clean source = local dir {clean_opcode_dir!r}")

    clean_data_cfg = build_side_data_cfg(
        cfg.data, use_hf_streaming,
        local_dir=clean_opcode_dir, hf_category=clean_hf_category,
    )
    clean_data_cfg = force_test_split(clean_data_cfg)
    clean_datasets, _ = build_datasets(clean_data_cfg)
    clean_rows = get_raw_rows(clean_datasets["test"])

    # ---------- Perturbed side ----------
    if perturbed_opcode_dir:
        print(f"[inference] perturbed source = LOCAL dir {perturbed_opcode_dir!r}")
        perturbed_data_cfg = build_side_data_cfg(
            cfg.data, use_hf_streaming=False,
            local_dir=perturbed_opcode_dir, hf_category=None,
        )
    else:
        if not use_hf_streaming:
            raise ValueError("No perturbed source configured")
        perturbed_hf_category = cfg.data.get("perturbed_hf_category")
        if not perturbed_hf_category:
            raise ValueError("need data.perturbed_hf_category")
        print(f"[inference] perturbed source = HF category {perturbed_hf_category!r}")
        perturbed_data_cfg = build_side_data_cfg(
            cfg.data, use_hf_streaming=True,
            local_dir=None, hf_category=perturbed_hf_category,
        )

    perturbed_data_cfg = force_test_split(perturbed_data_cfg)
    perturbed_datasets, _ = build_datasets(perturbed_data_cfg)
    perturbed_rows = get_raw_rows(perturbed_datasets["test"])

    # ---------- Pair by sha256 ----------
    perturbed_by_sha = {
        sha256: (label, get_mn)
        for label, sha256, get_mn in perturbed_rows
    }
    paired_samples = []
    missing = label_mismatch = 0
    for label, sha256, get_clean in clean_rows:
        match = perturbed_by_sha.get(sha256)
        if match is None:
            missing += 1
            continue
        p_label, get_pert = match
        if p_label != label:
            label_mismatch += 1
            continue
        paired_samples.append((get_clean, get_pert, label, sha256))

    print(
        f"[inference] paired {len(paired_samples)} samples "
        f"(clean={len(clean_rows)}, perturbed={len(perturbed_rows)}, "
        f"missing={missing}, label_mismatches={label_mismatch})"
    )

    # ---------- Models ----------
    classifier = build_classifier(cfg, vocab, device)

    bos_id = getattr(vocab, "bos_id", None) or vocab.pad_id
    if getattr(vocab, "bos_id", None) is None:
        print(f"[bos] WARNING: falling back to pad_id = {bos_id}")

    vae_cfg = load_config(cfg.vae.config_path)
    vae = VAE(vocab.size, vocab.pad_id, bos_id, vae_cfg).to(device)
    load_model_weights(vae, cfg.vae.checkpoint_path, device)
    vae.eval()

    diffusion = None
    purify_steps = None
    if method == "vae_diffusion":
        diff_cfg = load_config(cfg.diffusion.config_path)
        diffusion = DiffusionPurifier(diff_cfg).to(device)
        load_model_weights(diffusion, cfg.diffusion.checkpoint_path, device)
        diffusion.eval()
        purify_steps = cfg.diffusion.get("purify_steps") or diff_cfg.purification.purify_steps

    # ---------- Run ----------
    os.makedirs(os.path.dirname(cfg.output.results_path), exist_ok=True)
    if cfg.output.save_purified_opcode_records:
        os.makedirs(cfg.output.purified_records_dir, exist_ok=True)

    samples = paired_samples
    if args.limit is not None:
        samples = samples[: args.limit]
        print(f"[inference] --limit={args.limit} -> {len(samples)}/{len(paired_samples)}")

    results = []
    n_gate_used = 0

    with open(cfg.output.results_path, "w") as out_f:
        for get_clean, get_pert, label, sha256 in tqdm(samples, desc="[inference]"):
            clean_ids = torch.tensor(
                [vocab.encode(get_clean(), cfg.data.max_seq_len)], device=device
            )
            pred_clean, prob_clean = classify(classifier, clean_ids)

            pert_ids = torch.tensor(
                [vocab.encode(get_pert(), cfg.data.max_seq_len)], device=device
            )
            pred_perturbed, prob_perturbed = classify(classifier, pert_ids)

            purified_ids = run_purification(
                method, vae, diffusion, pert_ids, purify_steps
            )
            pred_purified, prob_purified = classify(classifier, purified_ids)

            clean_purified_ids = run_purification(
                method, vae, diffusion, clean_ids, purify_steps
            )
            pred_clean_purified, prob_clean_purified = classify(
                classifier, clean_purified_ids
            )

            p_lab = LABELS[pred_perturbed.item()]
            u_lab = LABELS[pred_purified.item()]
            c_lab = LABELS[pred_clean.item()]
            cp_lab = LABELS[pred_clean_purified.item()]

            conf_p = prob_perturbed.max().item()
            conf_u = prob_purified.max().item()

            # ----- confidence gate -----
            final_lab, gate_source = apply_confidence_gate(
                p_lab, conf_p, u_lab, conf_u,
                use_gate, mal_min_conf, benign_min_conf,
            )
            if gate_source == "perturbed_gate":
                n_gate_used += 1

            flipped = p_lab != u_lab
            flip_dir = f"{p_lab}_to_{u_lab}" if flipped else None
            flipped_clean = c_lab != cp_lab
            clean_flip_dir = f"{c_lab}_to_{cp_lab}" if flipped_clean else None

            record = {
                "sha256": sha256,
                "true_label": LABELS[label],
                "purification_method": method,
                "pred_clean": c_lab,
                "pred_perturbed": p_lab,
                "pred_purified": u_lab,
                "pred_final": final_lab,              # after confidence gate
                "pred_source": gate_source,           # "purified" | "perturbed_gate"
                "pred_clean_purified": cp_lab,
                "conf_clean": prob_clean.max().item(),
                "conf_perturbed": conf_p,
                "conf_purified": conf_u,
                "conf_clean_purified": prob_clean_purified.max().item(),
                "flipped_by_purification": flipped,
                "flip_direction": flip_dir,
                "flipped_clean_by_purification": flipped_clean,
                "clean_flip_direction": clean_flip_dir,
            }
            results.append(record)
            out_f.write(json.dumps(record) + "\n")

            if cfg.output.save_purified_opcode_records:
                recs = vocab.decode_to_records(purified_ids[0].tolist())
                with open(
                    os.path.join(cfg.output.purified_records_dir, f"{sha256}.json"), "w"
                ) as pf:
                    json.dump(recs, pf)

    print(f"[gate] samples overridden to classifier-only: {n_gate_used}/{len(results)}")

    # ---------- Summaries ----------
    malicious_results = [r for r in results if r["true_label"] == "malicious"]
    benign_results = [r for r in results if r["true_label"] == "benign"]

    def rate(subset, key, target):
        if not subset:
            return None
        return sum(1 for r in subset if r[key] == target) / len(subset)

    def avg_conf(subset, key):
        if not subset:
            return None
        return sum(r[key] for r in subset) / len(subset)

    if malicious_results:
        n_m = len(malicious_results)
        n_flipped_m, n_recovered, n_broken = flip_counts_generic(
            malicious_results, "flipped_by_purification", "flip_direction"
        )
        n_flipped_clean_m, _, n_broken_clean = flip_counts_generic(
            malicious_results, "flipped_clean_by_purification", "clean_flip_direction"
        )
        print_metrics(f"inference summary - MALICIOUS ONLY (purification={method})", {
            "n_samples": n_m,
            "detection_rate_clean": rate(malicious_results, "pred_clean", "malicious"),
            "detection_rate_perturbed_no_purification": rate(malicious_results, "pred_perturbed", "malicious"),
            "detection_rate_after_purification": rate(malicious_results, "pred_purified", "malicious"),
            "detection_rate_final_gated": rate(malicious_results, "pred_final", "malicious"),
            "detection_rate_clean_after_purification_no_attack": rate(malicious_results, "pred_clean_purified", "malicious"),
            "avg_confidence_purified": avg_conf(malicious_results, "conf_purified"),
            "n_flipped_by_purification": n_flipped_m,
            "n_recovered_benign_to_malicious": n_recovered,
            "n_broken_malicious_to_benign": n_broken,
            "n_broken_clean_malicious_to_benign_no_attack": n_broken_clean,
        })

    if benign_results:
        n_b = len(benign_results)
        n_flipped_b, n_new_fp, n_fixed_fp = flip_counts_generic(
            benign_results, "flipped_by_purification", "flip_direction"
        )
        print_metrics(f"inference summary - BENIGN ONLY (purification={method})", {
            "n_samples": n_b,
            "false_positive_rate_clean": rate(benign_results, "pred_clean", "malicious"),
            "false_positive_rate_perturbed_no_purification": rate(benign_results, "pred_perturbed", "malicious"),
            "false_positive_rate_after_purification": rate(benign_results, "pred_purified", "malicious"),
            "false_positive_rate_final_gated": rate(benign_results, "pred_final", "malicious"),
            "false_positive_rate_clean_after_purification_no_attack": rate(benign_results, "pred_clean_purified", "malicious"),
            "n_new_false_positives_from_purification": n_new_fp,
            "n_false_positives_fixed_by_purification": n_fixed_fp,
        })

    n = len(results)
    if n:
        acc_clean = sum(1 for r in results if r["pred_clean"] == r["true_label"]) / n
        acc_perturbed = sum(1 for r in results if r["pred_perturbed"] == r["true_label"]) / n
        acc_purified = sum(1 for r in results if r["pred_purified"] == r["true_label"]) / n
        acc_final = sum(1 for r in results if r["pred_final"] == r["true_label"]) / n
        acc_clean_purified = sum(1 for r in results if r["pred_clean_purified"] == r["true_label"]) / n

        print_metrics(f"inference summary - OVERALL (purification={method})", {
            "n_samples": n,
            "n_malicious": len(malicious_results),
            "n_benign": len(benign_results),
            "accuracy_clean": acc_clean,
            "accuracy_perturbed_no_purification": acc_perturbed,
            "accuracy_after_purification": acc_purified,
            "accuracy_final_gated": acc_final,          # ← main number with gate
            "accuracy_clean_after_purification_no_attack": acc_clean_purified,
            "n_gate_overrides": n_gate_used,
            "results_path": cfg.output.results_path,
        })


if __name__ == "__main__":
    main()