"""
Inference: clean + perturbed -> classify -> (optional purify) -> classify again.

Methods:
  vae_only | vae_diffusion | dae_only | discrete_diff
  rs_opcode          — randomized ablation smoothing only (no generative purify)
  discrete_then_rs   — discrete_diff purify, then RS vote on purified sequence
  vae_then_rs        — VAE purify, then RS vote on purified sequence

============================================================
HOW TO RUN
============================================================
# Randomized smoothing only (needs rs_opcode_best.pt)
python inference.py --config configs/inference_config.yaml \\
  --purification-method rs_opcode --limit 500

# Discrete then RS
python inference.py --config configs/inference_config.yaml \\
  --purification-method discrete_then_rs --t-start 45 --limit 500

# VAE then RS
python inference.py --config configs/inference_config.yaml \\
  --purification-method vae_then_rs --limit 500

# RS with VAE escalation on uncertain "benign" calls only
python inference.py --config configs/inference_config.yaml \\
  --purification-method rs_escalate_vae --limit 500

# Classic generative
python inference.py --config configs/inference_config.yaml \\
  --purification-method discrete_diff --t-start 45 --limit 500
python inference.py --config configs/inference_config.yaml \\
  --purification-method vae_only --limit 500

============================================================
GATING
============================================================
The gate decides, per-sample, whether to trust the plain classifier's
prediction on the (unpurified) perturbed input, or to fall back to the
purified / RS-vote prediction:

  - If gating is OFF, the purified/RS-vote prediction is always used
    (this is the old un-gated behavior).
  - If gating is ON: when the classifier's own confidence on the
    perturbed input is >= gate_conf_threshold, that classifier prediction
    is trusted directly (no purification needed for this sample).
    Otherwise, the purified/RS-vote prediction is used.

Toggle via config (purification.use_gating / purification.gate_conf_threshold)
or via CLI (--disable-gating / --gate-conf-threshold).

NOTE: this gate trusts the plain classifier's confidence on the *perturbed*
(un-purified) input. Under an evasion attack that confidence is exactly what
the attacker is optimizing against — a sample can be confidently misclassified
on purpose. So use_gating defaults to OFF; only turn it on if you've verified
it helps on your attack set.

============================================================
RS ESCALATION (rs_escalate_vae)
============================================================
A cascade instead of a single fixed pipeline: run the cheap RS vote first
(same as rs_opcode). Only for samples RS calls "benign" with confidence below
escalate_uncertain_max (a borderline call) do we spend the extra cost of
VAE-purifying and re-voting with RS; that second opinion only overrides to
"malicious" if its own confidence is >= escalate_conf_threshold. This aims to
recover some of what plain RS misses without inheriting the VAE's much higher
false-positive rate on samples RS was already confident about.
Tune via purification.escalate_uncertain_max / escalate_conf_threshold, or
--escalate-uncertain-max / --escalate-conf-threshold.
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

try:
    from models_dae import DAE
except ImportError:
    DAE = None

try:
    from models_discrete_diff import MaskedDiscreteDiffusion
except ImportError:
    MaskedDiscreteDiffusion = None

try:
    from rs_opcode import smoothed_predict
except ImportError:
    smoothed_predict = None

LABELS = {0: "benign", 1: "malicious"}
VALID_METHODS = (
    "vae_only",
    "vae_diffusion",
    "dae_only",
    "discrete_diff",
    "rs_opcode",
    "discrete_then_rs",
    "vae_then_rs",
    "rs_escalate_vae",
)


def load_model_weights(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    print(f"[loaded] {path}")
    return model


def import_class(dotted_path):
    module_path, class_name = dotted_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), class_name)


def add_source_dir_to_path(source_dir):
    source_dir = os.path.abspath(os.path.expanduser(source_dir))
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"classifier.source_dir={source_dir!r} does not exist")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)


def build_classifier_from_ckpt(cfg_cls, vocab, device, checkpoint_path):
    source_dir = (
        cfg_cls.get("source_dir")
        if hasattr(cfg_cls, "get")
        else getattr(cfg_cls, "source_dir", None)
    )
    if source_dir:
        add_source_dir_to_path(source_dir)
    cls_cfg = load_config(cfg_cls.config_path)
    ClassifierClass = import_class(cfg_cls.model_class)
    from config import ModelConfig

    model_section = cls_cfg.model
    model_kwargs = (
        dict(model_section.items()) if hasattr(model_section, "items") else dict(model_section)
    )
    model_kwargs["vocab_size"] = vocab.size
    model_cfg = ModelConfig(**model_kwargs)
    if vocab.pad_id != 0:
        raise ValueError("vocab.pad_id must be 0")
    model = ClassifierClass(model_cfg).to(device)
    load_model_weights(model, checkpoint_path, device)
    model.eval()
    return model


def build_classifier(cfg, vocab, device):
    """
    Convenience wrapper around build_classifier_from_ckpt: builds the plain
    (non-purification) classifier straight from the inference config's
    `classifier:` section. Used by external scripts — e.g.
    generate_experimental_attacks.py — that only need something to score
    candidate perturbations against (GA/RL attacks, only-correct-clean
    filtering) without loading any VAE/DAE/diffusion/RS purification models.
    """
    return build_classifier_from_ckpt(
        cfg.classifier, vocab, device, cfg.classifier.checkpoint_path
    )


def classify(classifier, token_ids):
    with torch.no_grad():
        logits = classifier(token_ids)
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
    return pred, probs


def resolve_purification_method(cfg, cli_override):
    method = cli_override or cfg.get("purification", {}).get("method", "vae_only")
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    return method


def run_purification(method, vae, dae, disc_diff, diffusion, ids, purify_steps, t_start):
    """Returns purified token ids. For rs_opcode, returns ids unchanged (vote is separate)."""
    with torch.no_grad():
        if method in ("rs_opcode",):
            return ids
        if method in ("discrete_diff", "discrete_then_rs"):
            return disc_diff.purify(ids, t_start=t_start)
        if method == "dae_only":
            logits, _ = dae(ids, teacher_forcing_ratio=0.0)
            return logits.argmax(dim=-1)
        if method in ("vae_only", "vae_diffusion", "vae_then_rs"):
            mu, logvar = vae.encoder(ids)
            z = vae.reparameterize(mu, logvar)
            if method == "vae_diffusion":
                z = diffusion.purify(z, n_steps=purify_steps)
            recon_logits = vae.decoder(z, target_ids=None, teacher_forcing_ratio=0.0)
            return recon_logits.argmax(dim=-1)
        raise ValueError(method)


def classify_maybe_rs(classifier, rs_classifier, ids, pad_id, method, rs_n, rs_p):
    """
    If method uses RS on this tensor, use smoothed_predict with rs_classifier
    (falls back to classifier if rs model not loaded).
    """
    use_rs = method in (
        "rs_opcode",
        "discrete_then_rs",
        "vae_then_rs",
        "rs_escalate_vae",
    )
    if use_rs:
        if smoothed_predict is None:
            raise ImportError("rs_opcode.smoothed_predict required")
        model = rs_classifier if rs_classifier is not None else classifier
        pred, probs, _ = smoothed_predict(
            model, ids, pad_id, ablation_prob=rs_p, n_votes=rs_n
        )
        return pred, probs
    return classify(classifier, ids)


def purify_and_classify(
    method,
    classifier,
    rs_classifier,
    vae,
    dae,
    disc_diff,
    diffusion,
    ids,
    pad_id,
    purify_steps,
    t_start,
    rs_n,
    rs_p,
    escalate_uncertain_max,
    escalate_conf_threshold,
):
    """
    Runs one input through the chosen method and returns (pur_ids, pred, prob).

    For "rs_escalate_vae": start from a cheap RS vote on the *raw* (un-purified)
    ids — this is the same base decision as plain rs_opcode. Only if that vote
    says "benign" with confidence BELOW escalate_uncertain_max (i.e. it's a
    borderline call, a real candidate for a missed evasion) do we spend the
    extra cost of VAE-purifying the sample and re-voting with RS on top. We
    only accept that second opinion's "malicious" verdict if its confidence is
    >= escalate_conf_threshold. This targets exactly the subset RS is unsure
    about, so samples RS is already confidently correct on (most benign
    traffic) are never touched by the VAE's higher false-positive rate.
    """
    if method == "rs_escalate_vae":
        pred_u, prob_u = classify_maybe_rs(
            classifier, rs_classifier, ids, pad_id, "rs_opcode", rs_n, rs_p
        )
        pur_ids = ids
        is_benign = pred_u.item() == 0
        conf = prob_u.max().item()
        if is_benign and conf < escalate_uncertain_max:
            vae_ids = run_purification(
                "vae_only", vae, dae, disc_diff, diffusion, ids, purify_steps, t_start
            )
            pred_v, prob_v = classify_maybe_rs(
                classifier, rs_classifier, vae_ids, pad_id, "rs_opcode", rs_n, rs_p
            )
            if pred_v.item() == 1 and prob_v.max().item() >= escalate_conf_threshold:
                pred_u, prob_u, pur_ids = pred_v, prob_v, vae_ids
        return pur_ids, pred_u, prob_u

    pur_ids = run_purification(
        method, vae, dae, disc_diff, diffusion, ids, purify_steps, t_start
    )
    pred_u, prob_u = classify_maybe_rs(
        classifier, rs_classifier, pur_ids, pad_id, method, rs_n, rs_p
    )
    return pur_ids, pred_u, prob_u


def apply_gates(p_lab, conf_p, u_lab, conf_u, use_gating, conf_threshold, method):
    """
    Gate decision:
      - purified_src is what we fall back to: the RS-vote label for
        rs_opcode, otherwise the purified-and-reclassified label.
      - If gating is disabled, always trust purified_src (old un-gated
        behavior — every sample goes through the purifier/RS vote).
      - If gating is enabled: trust the plain classifier's own prediction
        on the (unpurified) perturbed input directly whenever its
        confidence is >= conf_threshold. Only fall back to the purifier
        when the classifier itself isn't confident.
    """
    purified_src = (
        "rs_vote" if method in ("rs_opcode", "rs_escalate_vae") else "purified"
    )

    if not use_gating:
        return u_lab, purified_src

    if conf_p >= conf_threshold:
        return p_lab, "cls_confident"

    return u_lab, purified_src


def build_side_data_cfg(base_data_cfg, use_hf_streaming, local_dir=None, hf_category=None):
    data_cfg = copy.deepcopy(base_data_cfg)
    try:
        data_cfg["use_hf_streaming"] = use_hf_streaming
    except TypeError:
        data_cfg.use_hf_streaming = use_hf_streaming
    if use_hf_streaming:
        if not hf_category:
            raise ValueError("need hf_category")
        try:
            data_cfg["hf_opcode_categories"] = [hf_category]
        except TypeError:
            data_cfg.hf_opcode_categories = [hf_category]
    else:
        if not local_dir:
            raise ValueError("need local_dir")
        try:
            data_cfg["opcode_dirs"] = [local_dir]
            data_cfg["hf_opcode_categories"] = None
        except TypeError:
            data_cfg.opcode_dirs = [local_dir]
            data_cfg.hf_opcode_categories = None
        try:
            has_mp = bool(data_cfg.get("manifest_paths"))
        except Exception:
            has_mp = bool(getattr(data_cfg, "manifest_paths", None))
        if not has_mp:
            try:
                hf_m = data_cfg.get("hf_manifest_files")
            except Exception:
                hf_m = getattr(data_cfg, "hf_manifest_files", None)
            if hf_m:
                try:
                    data_cfg["manifest_paths"] = list(hf_m)
                except TypeError:
                    data_cfg.manifest_paths = list(hf_m)
    return data_cfg


def get_raw_rows(dataset):
    if isinstance(dataset, OpcodeDataset):
        return [
            (label, sha256, (lambda m=mnemonics: m))
            for mnemonics, label, sha256 in dataset.samples
        ]
    if isinstance(dataset, OpcodeDatasetLazy):
        rows = []
        for opcode_source, label, sha256 in dataset.indexed:
            def _resolve(opcode_source=opcode_source, sha256=sha256):
                with open(_opcode_path(opcode_source, sha256)) as f:
                    records = json.load(f)
                return [r["mnemonic"] for r in records if "mnemonic" in r]
            rows.append((label, sha256, _resolve))
        return rows
    raise TypeError(type(dataset).__name__)


def flip_counts_generic(results_subset, flipped_key, direction_key):
    n_flipped = sum(1 for r in results_subset if r[flipped_key])
    n_to_mal = sum(1 for r in results_subset if r[direction_key] == "benign_to_malicious")
    n_to_ben = sum(1 for r in results_subset if r[direction_key] == "malicious_to_benign")
    return n_flipped, n_to_mal, n_to_ben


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

    
def load_paired_samples(cfg, limit=None, seed=42):
    """
    Same clean/perturbed pairing as main().
    Returns list of dicts:
      sha256, true_label (int 0/1), clean_mnemonics (callable or list),
      pert_mnemonics (callable or list)
    Used by recon_similarity.py / external scripts.
    """
    import random

    use_hf = bool(cfg.data.get("use_hf_streaming", False))
    pert_dir = cfg.data.get("perturbed_opcode_dir", None)

    if use_hf:
        clean_cat = cfg.data.get("clean_hf_category")
        if not clean_cat:
            raise ValueError("need clean_hf_category")
        clean_cfg = force_test_split(
            build_side_data_cfg(cfg.data, True, hf_category=clean_cat)
        )
    else:
        clean_dir = cfg.data.get("clean_opcode_dir") or (
            cfg.data.opcode_dirs[0] if cfg.data.get("opcode_dirs") else None
        )
        clean_cfg = force_test_split(
            build_side_data_cfg(cfg.data, False, local_dir=clean_dir)
        )
    clean_rows = get_raw_rows(build_datasets(clean_cfg)[0]["test"])

    if pert_dir:
        pert_cfg = force_test_split(
            build_side_data_cfg(cfg.data, False, local_dir=pert_dir)
        )
    else:
        if not use_hf:
            raise ValueError("No perturbed source")
        pcat = cfg.data.get("perturbed_hf_category")
        if not pcat:
            raise ValueError("need perturbed_hf_category")
        pert_cfg = force_test_split(
            build_side_data_cfg(cfg.data, True, hf_category=pcat)
        )
    pert_rows = get_raw_rows(build_datasets(pert_cfg)[0]["test"])

    by_sha = {sha: (lab, g) for lab, sha, g in pert_rows}
    paired = []
    for lab, sha, gc in clean_rows:
        m = by_sha.get(sha)
        if m is None:
            continue
        pl, gp = m
        if pl != lab:
            continue
        paired.append(
            {
                "sha256": sha,
                "true_label": lab,
                "clean_get": gc,
                "pert_get": gp,
            }
        )
    rng = random.Random(seed)
    rng.shuffle(paired)
    if limit is not None:
        paired = paired[: int(limit)]
    return paired

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--purification-method", choices=VALID_METHODS, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--t-start",
        type=int,
        default=None,
        help="discrete_diff mask strength (lower = gentler)",
    )
    parser.add_argument("--rs-votes", type=int, default=None)
    parser.add_argument("--rs-ablation-prob", type=float, default=None)
    parser.add_argument(
        "--disable-gating",
        action="store_true",
        help="turn off confidence gating; always use the purified/RS-vote prediction",
    )
    parser.add_argument(
        "--gate-conf-threshold",
        type=float,
        default=None,
        help="min classifier confidence on the perturbed input to skip purification",
    )
    parser.add_argument(
        "--escalate-uncertain-max",
        type=float,
        default=None,
        help="rs_escalate_vae: only escalate to VAE+RS when the base RS 'benign' "
        "confidence is below this",
    )
    parser.add_argument(
        "--escalate-conf-threshold",
        type=float,
        default=None,
        help="rs_escalate_vae: min VAE+RS confidence required to override to malicious",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    method = resolve_purification_method(cfg, args.purification_method)
    print(f"[inference] purification method = {method}")

    pur_cfg = cfg.get("purification", {})

    use_gating = bool(pur_cfg.get("use_gating", False))
    if args.disable_gating:
        use_gating = False
    gate_conf_threshold = (
        args.gate_conf_threshold
        if args.gate_conf_threshold is not None
        else float(pur_cfg.get("gate_conf_threshold", 0.9))
    )
    print(f"[gate] use_gating={use_gating} conf_threshold={gate_conf_threshold}")

    escalate_uncertain_max = (
        args.escalate_uncertain_max
        if args.escalate_uncertain_max is not None
        else float(pur_cfg.get("escalate_uncertain_max", 0.80))
    )
    escalate_conf_threshold = (
        args.escalate_conf_threshold
        if args.escalate_conf_threshold is not None
        else float(pur_cfg.get("escalate_conf_threshold", 0.98))
    )
    if method == "rs_escalate_vae":
        print(
            f"[escalate] uncertain_max={escalate_uncertain_max} "
            f"conf_threshold={escalate_conf_threshold}"
        )

    rs_sec = cfg.get("rs_opcode") or {}
    rs_n = args.rs_votes or int(rs_sec.get("n_votes", 32))
    rs_p = args.rs_ablation_prob or float(rs_sec.get("ablation_prob", 0.25))
    if method in ("rs_opcode", "discrete_then_rs", "vae_then_rs"):
        print(f"[rs] n_votes={rs_n} ablation_prob={rs_p}")

    vocab = Vocab(cfg.data.vocab_path)
    use_hf = bool(cfg.data.get("use_hf_streaming", False))
    pert_dir = cfg.data.get("perturbed_opcode_dir", None)

    if use_hf:
        clean_cat = cfg.data.get("clean_hf_category")
        if not clean_cat:
            raise ValueError("need clean_hf_category")
        print(f"[inference] clean = HF {clean_cat!r}")
        clean_cfg = force_test_split(
            build_side_data_cfg(cfg.data, True, hf_category=clean_cat)
        )
    else:
        clean_dir = cfg.data.get("clean_opcode_dir") or (
            cfg.data.opcode_dirs[0] if cfg.data.get("opcode_dirs") else None
        )
        print(f"[inference] clean = local {clean_dir!r}")
        clean_cfg = force_test_split(
            build_side_data_cfg(cfg.data, False, local_dir=clean_dir)
        )

    clean_rows = get_raw_rows(build_datasets(clean_cfg)[0]["test"])

    if pert_dir:
        print(f"[inference] perturbed = LOCAL {pert_dir!r}")
        pert_cfg = force_test_split(
            build_side_data_cfg(cfg.data, False, local_dir=pert_dir)
        )
    else:
        if not use_hf:
            raise ValueError("No perturbed source")
        pcat = cfg.data.get("perturbed_hf_category")
        if not pcat:
            raise ValueError("need perturbed_hf_category")
        print(f"[inference] perturbed = HF {pcat!r}")
        pert_cfg = force_test_split(
            build_side_data_cfg(cfg.data, True, hf_category=pcat)
        )

    pert_rows = get_raw_rows(build_datasets(pert_cfg)[0]["test"])
    by_sha = {sha: (lab, g) for lab, sha, g in pert_rows}
    paired, missing, mismatch = [], 0, 0
    for lab, sha, gc in clean_rows:
        m = by_sha.get(sha)
        if m is None:
            missing += 1
            continue
        pl, gp = m
        if pl != lab:
            mismatch += 1
            continue
        paired.append((gc, gp, lab, sha))
    print(f"[inference] paired={len(paired)} missing={missing} mismatch={mismatch}")

    # Standard classifier (clean metrics + non-RS paths)
    classifier = build_classifier_from_ckpt(
        cfg.classifier, vocab, device, cfg.classifier.checkpoint_path
    )

    # Optional RS-trained classifier
    rs_classifier = None
    need_rs = method in (
        "rs_opcode",
        "discrete_then_rs",
        "vae_then_rs",
        "rs_escalate_vae",
    )
    if need_rs:
        rs_ckpt = (cfg.get("rs_opcode") or {}).get(
            "checkpoint_path", "./checkpoints/rs_opcode_best.pt"
        )
        if os.path.isfile(rs_ckpt):
            rs_classifier = build_classifier_from_ckpt(
                cfg.classifier, vocab, device, rs_ckpt
            )
            print(f"[inference] RS classifier loaded from {rs_ckpt}")
        else:
            print(
                f"[warn] {rs_ckpt} missing — RS will use standard classifier "
                "(test-time ablation only, weaker)"
            )

    bos_id = getattr(vocab, "bos_id", None) or vocab.pad_id
    vae = dae = disc_diff = diffusion = None
    purify_steps = None
    t_start = 35

    need_vae = method in ("vae_only", "vae_diffusion", "vae_then_rs", "rs_escalate_vae")
    need_disc = method in ("discrete_diff", "discrete_then_rs")
    need_dae = method == "dae_only"

    if need_vae:
        vae_cfg = load_config(cfg.vae.config_path)
        vae = VAE(vocab.size, vocab.pad_id, bos_id, vae_cfg).to(device)
        load_model_weights(vae, cfg.vae.checkpoint_path, device)
        vae.eval()
        if method == "vae_diffusion":
            dcfg = load_config(cfg.diffusion.config_path)
            diffusion = DiffusionPurifier(dcfg).to(device)
            load_model_weights(diffusion, cfg.diffusion.checkpoint_path, device)
            diffusion.eval()
            purify_steps = cfg.diffusion.get("purify_steps") or 40

    if need_dae:
        if DAE is None:
            raise ImportError("models_dae.DAE required")
        sec = cfg.get("dae") or cfg.get("vae")
        dae = DAE(
            vocab.size, vocab.pad_id, bos_id, load_config(sec.get("config_path"))
        ).to(device)
        load_model_weights(dae, sec.get("checkpoint_path"), device)
        dae.eval()

    if need_disc:
        if MaskedDiscreteDiffusion is None:
            raise ImportError("models_discrete_diff required")
        dd = cfg.get("discrete_diff")
        if not dd:
            raise ValueError("need discrete_diff: in config")
        dcfg = load_config(dd.get("config_path"))
        disc_diff = MaskedDiscreteDiffusion(
            vocab.size, vocab.pad_id, vocab.size, dcfg
        ).to(device)
        load_model_weights(disc_diff, dd.get("checkpoint_path"), device)
        disc_diff.eval()
        t_start = (
            args.t_start if args.t_start is not None else int(dd.get("t_start", 35))
        )
        print(f"[inference] discrete_diff t_start={t_start}")

    os.makedirs(os.path.dirname(cfg.output.results_path) or ".", exist_ok=True)
    if cfg.output.save_purified_opcode_records:
        os.makedirs(cfg.output.purified_records_dir, exist_ok=True)

    samples = paired[: args.limit] if args.limit else paired
    if args.limit:
        print(f"[inference] limit={len(samples)}")

    results = []
    n_gate = 0
    with open(cfg.output.results_path, "w") as out_f:
        for gc, gp, lab, sha in tqdm(samples, desc="[inference]"):
            clean_ids = torch.tensor(
                [vocab.encode(gc(), cfg.data.max_seq_len)], device=device
            )
            pred_c, prob_c = classify(classifier, clean_ids)

            pert_ids = torch.tensor(
                [vocab.encode(gp(), cfg.data.max_seq_len)], device=device
            )
            pred_p, prob_p = classify(classifier, pert_ids)

            # Purify (identity for rs_opcode / base RS vote for rs_escalate_vae)
            # and classify, in one call.
            pur_ids, pred_u, prob_u = purify_and_classify(
                method,
                classifier,
                rs_classifier,
                vae,
                dae,
                disc_diff,
                diffusion,
                pert_ids,
                vocab.pad_id,
                purify_steps,
                t_start,
                rs_n,
                rs_p,
                escalate_uncertain_max,
                escalate_conf_threshold,
            )

            # Clean through same pipeline
            cp_ids, pred_cp, prob_cp = purify_and_classify(
                method,
                classifier,
                rs_classifier,
                vae,
                dae,
                disc_diff,
                diffusion,
                clean_ids,
                vocab.pad_id,
                purify_steps,
                t_start,
                rs_n,
                rs_p,
                escalate_uncertain_max,
                escalate_conf_threshold,
            )

            p_lab = LABELS[pred_p.item()]
            u_lab = LABELS[pred_u.item()]
            c_lab = LABELS[pred_c.item()]
            cp_lab = LABELS[pred_cp.item()]
            conf_p = prob_p.max().item()
            conf_u = prob_u.max().item()

            final_lab, src = apply_gates(
                p_lab,
                conf_p,
                u_lab,
                conf_u,
                use_gating,
                gate_conf_threshold,
                method,
            )
            if src not in ("purified", "rs_vote"):
                n_gate += 1

            flipped = p_lab != u_lab
            record = {
                "sha256": sha,
                "true_label": LABELS[lab],
                "purification_method": method,
                "pred_clean": c_lab,
                "pred_perturbed": p_lab,
                "pred_purified": u_lab,
                "pred_final": final_lab,
                "pred_source": src,
                "pred_clean_purified": cp_lab,
                "conf_clean": prob_c.max().item(),
                "conf_perturbed": conf_p,
                "conf_purified": conf_u,
                "conf_clean_purified": prob_cp.max().item(),
                "flipped_by_purification": flipped,
                "flip_direction": f"{p_lab}_to_{u_lab}" if flipped else None,
                "flipped_clean_by_purification": c_lab != cp_lab,
                "clean_flip_direction": f"{c_lab}_to_{cp_lab}" if c_lab != cp_lab else None,
            }
            results.append(record)
            out_f.write(json.dumps(record) + "\n")

    print(f"[gate] non-default decisions: {n_gate}/{len(results)}")

    mal = [r for r in results if r["true_label"] == "malicious"]
    ben = [r for r in results if r["true_label"] == "benign"]

    def rate(s, k, t):
        return None if not s else sum(1 for r in s if r[k] == t) / len(s)

    if mal:
        _, n_rec, n_brk = flip_counts_generic(
            mal, "flipped_by_purification", "flip_direction"
        )
        print_metrics(
            f"MALICIOUS ({method})",
            {
                "n": len(mal),
                "det_clean": rate(mal, "pred_clean", "malicious"),
                "det_perturbed": rate(mal, "pred_perturbed", "malicious"),
                "det_purified": rate(mal, "pred_purified", "malicious"),
                "det_final": rate(mal, "pred_final", "malicious"),
                "det_clean_purified": rate(mal, "pred_clean_purified", "malicious"),
                "n_recovered": n_rec,
                "n_broken": n_brk,
            },
        )
    if ben:
        _, n_fp, _ = flip_counts_generic(
            ben, "flipped_by_purification", "flip_direction"
        )
        print_metrics(
            f"BENIGN ({method})",
            {
                "n": len(ben),
                "fpr_clean": rate(ben, "pred_clean", "malicious"),
                "fpr_perturbed": rate(ben, "pred_perturbed", "malicious"),
                "fpr_purified": rate(ben, "pred_purified", "malicious"),
                "fpr_final": rate(ben, "pred_final", "malicious"),
                "fpr_clean_purified": rate(ben, "pred_clean_purified", "malicious"),
                "n_new_fp": n_fp,
            },
        )
    n = len(results)
    if n:
        print_metrics(
            f"OVERALL ({method})",
            {
                "n": n,
                "acc_clean": sum(
                    1 for r in results if r["pred_clean"] == r["true_label"]
                )
                / n,
                "acc_perturbed": sum(
                    1 for r in results if r["pred_perturbed"] == r["true_label"]
                )
                / n,
                "acc_purified": sum(
                    1 for r in results if r["pred_purified"] == r["true_label"]
                )
                / n,
                "acc_final": sum(
                    1 for r in results if r["pred_final"] == r["true_label"]
                )
                / n,
                "acc_clean_purified": sum(
                    1 for r in results if r["pred_clean_purified"] == r["true_label"]
                )
                / n,
                "n_gate": n_gate,
                "results": cfg.output.results_path,
            },
        )


if __name__ == "__main__":
    main()