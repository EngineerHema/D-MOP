"""
Inference pipeline: real opcode sequence -> perturb -> classify (no purification)
                     -> purify (VAE only, or VAE + diffusion) -> classify again.

Driven entirely by configs/inference_config.yaml.

Every run ALWAYS reports FOUR classifications per sample so you can see
purification's effect from every angle:
    - pred_clean            : classifier on the original, unperturbed
                               sequence. No purification involved at all.
    - pred_perturbed        : classifier on the perturbed sequence, BEFORE
                               any purification. The "no purification"
                               attack baseline.
    - pred_purified         : classifier on the perturbed sequence AFTER
                               purification. This is the number that
                               matters operationally (does purification
                               recover/hurt detection under attack).
    - pred_clean_purified   : classifier on the CLEAN sequence after being
                               run through the SAME purification pipeline,
                               with no attack involved at all. This isolates
                               purification's own destructive effect from
                               its response to an actual perturbation --
                               e.g. if benign FPR spikes under
                               pred_purified, pred_clean_purified tells you
                               whether that's purification overreacting to
                               the attack, or whether purification is just
                               generally destructive to this classifier's
                               decision boundary regardless of input.

Which purification technique produces pred_purified / pred_clean_purified is
controlled by cfg.purification.method, one of:
    - "vae_only"       : encode -> decode through the VAE, skip the diffusion
                         purifier entirely. Tells you whether the VAE's
                         encode/decode bottleneck alone removes the perturbation.
    - "vae_diffusion"  : encode -> diffusion purify in latent space -> decode.
                         The full pipeline as originally written.

The summary at the end always reports:
    - perturbed-vs-purified difference (does purification help under attack)
    - clean-vs-clean_purified difference (does purification hurt with no
      attack at all -- purification's own cost, isolated)
regardless of which purification method was used, so both effects are
directly comparable.

Every sample -- malicious AND benign -- goes through the full pipeline.
Three summaries are printed at the end:
    - MALICIOUS ONLY : detection-rate framing (higher = better).
    - BENIGN ONLY    : false-positive-rate framing (lower = better) -- this
                        is what tells you whether purification is hurting
                        benign samples (e.g. flipping them to "malicious"),
                        both under attack and with no attack at all.
    - OVERALL        : both classes combined, accuracy framing.
Each includes rates, average predicted-class confidence, and raw sample/flip
counts. results_path now contains a record for every sample (both classes),
not just malicious ones.

DATA SOURCE (local dirs OR Hugging Face streaming)
----------------------------------------------------
Clean and perturbed opcode sequences can each come from either:
  - a local directory of <sha256>.json files (cfg.data.clean_opcode_dir /
    cfg.data.perturbed_opcode_dir), or
  - a Hugging Face-hosted shard category (cfg.data.clean_hf_category /
    cfg.data.perturbed_hf_category), when cfg.data.use_hf_streaming: true.

Both sides read the SAME manifest (cfg.data.manifest_paths /
cfg.data.hf_manifest_files); only the opcode source differs per side. This
mirrors how build_opcode_sources()/HFShardStore work in hf_stream.py: only
shards actually needed for the samples being read are downloaded, and
anything already extracted under cfg.data.cache_dir is reused as-is with no
re-download (see HFShardStore._ensure_shard's cache-hit path).

IMPORTANT: classifier.model_class in the config must point to your actual
classifier model class (e.g. "classifier_model.CNNLSTMClassifier") so the
architecture matches classifier_checkpoint's state_dict exactly. This file
does NOT reimplement your classifier -- it imports it dynamically.

Usage:
    python inference.py --config configs/inference_config.yaml
    python inference.py --config configs/inference_config.yaml --purification-method vae_only
    python inference.py --config configs/inference_config.yaml --purification-method vae_diffusion
"""

import argparse
import copy
import importlib
import json
import os
import random
import sys

import torch
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import (
    build_datasets,
    perturb_sequence,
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
    """Load just the model weights from a training checkpoint, for eval-only
    use. utils.load_checkpoint() can't be reused here: its signature is
    (model, optimizer, path, device) and it unconditionally calls
    optimizer.load_state_dict(...), which inference.py has no optimizer to
    give it (and shouldn't fake, since that would silently skip a real
    error if the checkpoint's optimizer_state_dict were ever missing during
    actual training use). This reads the same checkpoint file and pulls out
    only "model_state_dict"; the checkpoint's optimizer/epoch/metrics data
    is loaded by torch.load but simply not used."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[loaded] {path}")
    return model


def import_class(dotted_path):
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def add_source_dir_to_path(source_dir):
    """Put the training project's root on sys.path so classifier_model.py and
    its sibling config.py can be imported directly from where they live,
    instead of being copied next to inference.py."""
    source_dir = os.path.abspath(os.path.expanduser(source_dir))
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(
            f"classifier.source_dir={source_dir!r} does not exist -- point it "
            "at the folder that contains classifier_model.py and config.py"
        )
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)


def build_classifier(cfg, vocab, device):
    # cfg.classifier.source_dir (optional): path to the training project
    # folder containing classifier_model.py + config.py. When set, that
    # folder is added to sys.path so both modules import straight from
    # there -- no need to copy classifier_model.py/config.py into this
    # project. If unset, falls back to whatever's already importable
    # (e.g. files copied alongside inference.py, as before).
    source_dir = cfg.classifier.get("source_dir") if hasattr(cfg.classifier, "get") \
        else getattr(cfg.classifier, "source_dir", None)
    if source_dir:
        add_source_dir_to_path(source_dir)

    cls_cfg = load_config(cfg.classifier.config_path)
    ClassifierClass = import_class(cfg.classifier.model_class)

    # classifier_model.CNNLSTMClassifier.__init__ takes a single ModelConfig
    # object (from the same `config.py` your training code imports it from --
    # that module must be importable alongside classifier_model.py, which is
    # what cfg.classifier.source_dir above takes care of). It reads
    # cfg.vocab_size off that object itself (not passed separately), and
    # hardcodes padding_idx=0 internally, so pad_id is not passed at all.
    from config import ModelConfig

    model_section = cls_cfg.model
    model_kwargs = dict(model_section.items()) if hasattr(model_section, "items") else dict(model_section)
    model_kwargs["vocab_size"] = vocab.size
    model_cfg = ModelConfig(**model_kwargs)

    if vocab.pad_id != 0:
        raise ValueError(
            f"vocab.pad_id={vocab.pad_id}, but CNNLSTMClassifier hardcodes "
            "padding_idx=0 internally -- your pad token must be id 0 or the "
            "embedding lookup for padding will silently be wrong."
        )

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
    """CLI flag wins if given; otherwise cfg.purification.method; otherwise
    fall back to the historical default (full vae_diffusion pipeline)."""
    method = cli_override or cfg.get("purification", {}).get("method", "vae_diffusion")
    if method not in VALID_METHODS:
        raise ValueError(f"purification method must be one of {VALID_METHODS}, got {method!r}")
    return method


def run_purification(method, vae, diffusion, ids, purify_steps):
    """Always purifies (there is no 'skip' option here). Works on ANY input
    ids -- perturbed OR clean -- since the pipeline itself doesn't care
    which one it's given. Returns purified token ids."""
    with torch.no_grad():
        mu, logvar = vae.encoder(ids)
        z = vae.reparameterize(mu, logvar)

        if method == "vae_diffusion":
            z = diffusion.purify(z, n_steps=purify_steps)
        # method == "vae_only" -> skip diffusion, decode straight from z

        recon_logits = vae.decoder(z)
        purified_ids = recon_logits.argmax(dim=-1)

    return purified_ids


def build_side_data_cfg(base_data_cfg, use_hf_streaming, local_dir=None, hf_category=None):
    """Returns a deepcopy of base_data_cfg with ONLY this side's opcode
    source overridden, leaving manifest_paths / hf_manifest_files (shared
    by both sides) untouched.

    This is the fix for a real bug: previously only cfg.data["opcode_dirs"]
    was overridden per side. That's a no-op under HF streaming, because
    build_opcode_sources() branches on cfg.data.use_hf_streaming and, when
    true, builds sources from cfg.data.hf_opcode_categories instead of
    opcode_dirs entirely -- so both the "clean" and "perturbed" datasets
    would silently read from the SAME HF category (whatever
    hf_opcode_categories was set to at the top level), comparing clean vs.
    clean instead of clean vs. perturbed. Overriding hf_opcode_categories
    per side here is what actually makes the two sides diverge.
    """
    data_cfg = copy.deepcopy(base_data_cfg)
    if use_hf_streaming:
        if not hf_category:
            raise ValueError(
                "use_hf_streaming=true requires both data.clean_hf_category "
                "and data.perturbed_hf_category to be set"
            )
        data_cfg["hf_opcode_categories"] = [hf_category]
    else:
        if not local_dir:
            raise ValueError(
                "use_hf_streaming=false requires clean_opcode_dir / "
                "perturbed_opcode_dir (or opcode_dirs) to be set"
            )
        data_cfg["opcode_dirs"] = [local_dir]
    return data_cfg


def get_raw_rows(dataset):
    """Returns a uniform list of (label, sha256, get_mnemonics) regardless of
    which dataset backend build_datasets() handed back:

      - OpcodeDataset (data.lazy_loading: false, the default): mnemonics
        were already read into memory as dataset.samples entries of
        (mnemonics, label, sha256). get_mnemonics() here is just a closure
        returning that already-in-memory list -- no I/O.

      - OpcodeDatasetLazy (data.lazy_loading: true): dataset.indexed only
        holds (opcode_source, label, sha256) -- the whole point of lazy
        loading is that the opcode json file for a sample is NOT read until
        something actually needs its mnemonics. get_mnemonics() here opens
        and parses that one file, using the exact same _opcode_path()
        resolution data.py's own OpcodeDatasetLazy.__getitem__ uses
        (including triggering an on-demand HF shard download for
        HFShardStore-backed sources, cached afterward).

    Callers should NOT call get_mnemonics() for every row up front -- doing
    so throws away the lazy-loading benefit entirely (back to reading every
    opcode file on disk, twice, for both the clean and perturbed sides).
    Instead: use the (label, sha256) part to do sha256 pairing and apply
    --limit first, and only call get_mnemonics() for rows that survive
    both steps.
    """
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

    raise TypeError(
        f"get_raw_rows() doesn't know how to read rows from dataset type "
        f"{type(dataset).__name__} -- expected OpcodeDataset or "
        f"OpcodeDatasetLazy (see data.py)."
    )


def flip_counts_generic(results_subset, flipped_key, direction_key):
    """Generic version of the flip-counting logic, parameterized by which
    pair of record keys to read. Used for both the perturbed->purified
    flips and the clean->clean_purified flips (same shape, different keys)."""
    n_flipped = sum(1 for r in results_subset if r[flipped_key])
    n_to_malicious = sum(1 for r in results_subset if r[direction_key] == "benign_to_malicious")
    n_to_benign = sum(1 for r in results_subset if r[direction_key] == "malicious_to_benign")
    return n_flipped, n_to_malicious, n_to_benign


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument(
        "--purification-method",
        choices=VALID_METHODS,
        default=None,
        help="Override cfg.purification.method: 'vae_only' (VAE encode/decode, "
             "no diffusion) or 'vae_diffusion' (full pipeline). Every run always "
             "reports clean / perturbed(no purification) / purified / "
             "clean_purified so all four are directly comparable. Defaults to "
             "config value, or 'vae_diffusion' if unset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run inference on the first N paired samples (clean+"
             "perturbed, both classes combined), instead of the full set. "
             "Useful for quick smoke tests. If not given, runs on all "
             "available samples (the previous default behavior).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)

    method = resolve_purification_method(cfg, args.purification_method)
    print(f"[inference] purification method = {method}")

    vocab = Vocab(cfg.data.vocab_path)

    # Inference never trains/validates -- use 100% of the provided manifest(s)
    # as the evaluation set, regardless of what train_split/val_split/test_split
    # (if any) are set to in the config. We force this here rather than relying
    # on split_samples()'s exact ratio semantics, since we can't verify those
    # from inference.py alone.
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

    use_hf_streaming = bool(cfg.data.get("use_hf_streaming", False))

    if use_hf_streaming:
        clean_hf_category = cfg.data.get("clean_hf_category")
        perturbed_hf_category = cfg.data.get("perturbed_hf_category")
        clean_opcode_dir = perturbed_opcode_dir = None
        print(
            f"[inference] use_hf_streaming=true -- clean_hf_category="
            f"{clean_hf_category!r}, perturbed_hf_category={perturbed_hf_category!r}, "
            f"cache_dir={cfg.data.get('cache_dir', './hf_cache')!r} "
            "(shards already extracted under cache_dir are reused, not "
            "re-downloaded -- only missing shards trigger network I/O)"
        )
    else:
        clean_hf_category = perturbed_hf_category = None
        perturbed_opcode_dir = cfg.data.get("perturbed_opcode_dir")
        clean_opcode_dir = cfg.data.get("clean_opcode_dir") or (cfg.data.opcode_dirs[0]
            if cfg.data.get("opcode_dirs") else None)

    # --- clean samples (always loaded from clean_opcode_dir / clean_hf_category) ---
    clean_data_cfg = build_side_data_cfg(
        cfg.data, use_hf_streaming, local_dir=clean_opcode_dir, hf_category=clean_hf_category,
    )
    clean_data_cfg = force_test_split(clean_data_cfg)
    clean_datasets, _ = build_datasets(clean_data_cfg)
    # (label, sha256, get_mnemonics) -- get_mnemonics() only reads the opcode
    # file from disk when actually called (no-op / already-in-memory lookup
    # for eager OpcodeDataset; real file read for lazy OpcodeDatasetLazy).
    clean_rows = get_raw_rows(clean_datasets["test"])

    use_pregenerated_perturbed = bool(perturbed_hf_category) if use_hf_streaming else bool(perturbed_opcode_dir)

    if use_pregenerated_perturbed:
        # --- perturbed samples come from real, pre-generated files, NOT
        # perturb_sequence(). Same manifest, different opcode source. We pair
        # clean <-> perturbed by sha256 rather than assuming row order or
        # sample-count parity between the two sources. ---
        perturbed_data_cfg = build_side_data_cfg(
            cfg.data, use_hf_streaming, local_dir=perturbed_opcode_dir, hf_category=perturbed_hf_category,
        )
        perturbed_data_cfg = force_test_split(perturbed_data_cfg)
        perturbed_datasets, _ = build_datasets(perturbed_data_cfg)
        perturbed_rows = get_raw_rows(perturbed_datasets["test"])

        # sha256 -> (label, get_mnemonics). Building this dict only touches
        # labels/sha256s, never calls get_mnemonics(), so it's cheap even
        # under lazy_loading (no opcode files opened yet).
        perturbed_by_sha = {sha256: (label, get_mnemonics) for label, sha256, get_mnemonics in perturbed_rows}

        paired_samples = []  # (get_clean_mnemonics, get_perturbed_mnemonics, label, sha256)
        missing = 0
        label_mismatch = 0
        for label, sha256, get_clean_mnemonics in clean_rows:
            match = perturbed_by_sha.get(sha256)
            if match is None:
                missing += 1
                continue
            perturbed_label, get_perturbed_mnemonics = match
            if perturbed_label != label:
                label_mismatch += 1
                continue
            paired_samples.append((get_clean_mnemonics, get_perturbed_mnemonics, label, sha256))

        print(
            f"[inference] paired {len(paired_samples)} samples by sha256 "
            f"(clean={len(clean_rows)}, perturbed={len(perturbed_rows)}, "
            f"missing_in_perturbed_dir={missing}, label_mismatches={label_mismatch})"
        )
        test_samples = paired_samples
    else:
        # Fallback: no perturbed_opcode_dir/perturbed_hf_category set ->
        # perturb on the fly as before.
        test_samples = [(get_mnemonics, None, label, sha256) for label, sha256, get_mnemonics in clean_rows]

    classifier = build_classifier(cfg, vocab, device)

    # VAE is always needed (both methods use it); diffusion only for vae_diffusion.
    #
    # VAE.__init__ in models.py is (vocab_size, pad_id, bos_id, cfg) -- the
    # decoder (VAEDecoder / VAETransformerDecoder) needs a bos_id to seed
    # autoregressive decoding. This mirrors train_vae.py's own bos_id
    # resolution EXACTLY: Vocab doesn't always define a bos_id attribute
    # (it's optional, not a required part of the vocab format), and when
    # it's missing, train_vae.py falls back to using pad_id as the BOS
    # token instead. Whatever choice was made at training time is baked
    # into the checkpoint's decoder weights -- resolving bos_id any other
    # way here (e.g. requiring a "<BOS>" vocab entry) could silently seed
    # decoding with the wrong start token even though nothing would crash.
    bos_id = getattr(vocab, "bos_id", None)
    if bos_id is None:
        bos_id = vocab.pad_id
        print(f"[bos] WARNING: vocab has no bos_id. Falling back to pad_id = {bos_id}")
    else:
        print(f"[bos] using bos_id = {bos_id}")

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

    rng = random.Random(cfg.perturbation.seed)

    os.makedirs(os.path.dirname(cfg.output.results_path), exist_ok=True)
    if cfg.output.save_purified_opcode_records:
        os.makedirs(cfg.output.purified_records_dir, exist_ok=True)

    # Run every sample -- malicious AND benign -- through clean / perturbed /
    # purified / clean_purified classification. Benign samples are included
    # so we can see whether purification introduces new false positives
    # (flips a benign sample to "malicious") or otherwise degrades benign
    # accuracy, both under attack (pred_purified) and with NO attack at all
    # (pred_clean_purified) -- the latter isolates purification's own cost
    # from its response to a perturbation.
    samples_to_process = test_samples  # (clean_mn, perturbed_mn, label, sha256)
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError(f"--limit must be non-negative, got {args.limit}")
        samples_to_process = samples_to_process[: args.limit]
        print(
            f"[inference] --limit={args.limit} -> running on "
            f"{len(samples_to_process)}/{len(test_samples)} available samples"
        )
    else:
        print(f"[inference] no --limit given -> running on all {len(test_samples)} samples")
    results = []

    with open(cfg.output.results_path, "w") as out_f:
        for get_mnemonics, get_perturbed_mnemonics, label, sha256 in tqdm(samples_to_process, desc="[inference]"):
            # This is where opcode files are actually opened/parsed for
            # lazy_loading -- deliberately deferred until here, i.e. only
            # for samples that survived sha256 pairing AND --limit, not for
            # the full manifest.
            mnemonics = get_mnemonics()
            clean_ids = torch.tensor([vocab.encode(mnemonics, cfg.data.max_seq_len)], device=device)
            pred_clean, prob_clean = classify(classifier, clean_ids)

            if get_perturbed_mnemonics is not None:
                # Pre-generated perturbed opcode sequence loaded from
                # cfg.data.perturbed_opcode_dir / perturbed_hf_category
                # (paired to this clean sample by sha256 above) -- not
                # synthesized here.
                perturbed = get_perturbed_mnemonics()
            elif cfg.perturbation.method == "random_swap":
                # Fallback path, only reached if no pre-generated perturbed
                # source was set.
                perturbed = perturb_sequence(mnemonics, vocab, cfg.perturbation.n_swaps, rng)
            else:
                perturbed = mnemonics
            perturbed_ids = torch.tensor([vocab.encode(perturbed, cfg.data.max_seq_len)], device=device)
            pred_perturbed, prob_perturbed = classify(classifier, perturbed_ids)

            # Purification applied to the PERTURBED input -- the
            # operationally meaningful case (does purification recover
            # detection / avoid new false positives under attack).
            purified_ids = run_purification(method, vae, diffusion, perturbed_ids, purify_steps)
            pred_purified, prob_purified = classify(classifier, purified_ids)

            # Purification applied to the CLEAN input, with NO attack
            # involved at all. Isolates purification's own destructive
            # effect (if any) from its response to a perturbation -- e.g.
            # if benign samples flip to "malicious" here too, purification
            # itself is the problem, not just its reaction to an attack.
            clean_purified_ids = run_purification(method, vae, diffusion, clean_ids, purify_steps)
            pred_clean_purified, prob_clean_purified = classify(classifier, clean_purified_ids)

            # Direct per-sample comparison: did purification change the
            # verdict relative to the unpurified perturbed input?
            perturbed_label = LABELS[pred_perturbed.item()]
            purified_label = LABELS[pred_purified.item()]
            flipped = perturbed_label != purified_label
            flip_direction = None
            if flipped:
                flip_direction = f"{perturbed_label}_to_{purified_label}"

            # Same comparison, but clean vs. clean_purified -- purification's
            # cost with no attack in the picture at all.
            clean_label = LABELS[pred_clean.item()]
            clean_purified_label = LABELS[pred_clean_purified.item()]
            flipped_clean = clean_label != clean_purified_label
            clean_flip_direction = None
            if flipped_clean:
                clean_flip_direction = f"{clean_label}_to_{clean_purified_label}"

            record = {
                "sha256": sha256,
                "true_label": LABELS[label],
                "purification_method": method,
                "pred_clean": clean_label,
                "pred_perturbed": perturbed_label,
                "pred_purified": purified_label,
                "pred_clean_purified": clean_purified_label,
                "conf_clean": prob_clean.max().item(),
                "conf_perturbed": prob_perturbed.max().item(),
                "conf_purified": prob_purified.max().item(),
                "conf_clean_purified": prob_clean_purified.max().item(),
                "flipped_by_purification": flipped,
                "flip_direction": flip_direction,
                "flipped_clean_by_purification": flipped_clean,
                "clean_flip_direction": clean_flip_direction,
            }
            results.append(record)
            out_f.write(json.dumps(record) + "\n")

            if cfg.output.save_purified_opcode_records:
                purified_records = vocab.decode_to_records(purified_ids[0].tolist())
                out_path = os.path.join(cfg.output.purified_records_dir, f"{sha256}.json")
                with open(out_path, "w") as pf:
                    json.dump(purified_records, pf)

    malicious_results = [r for r in results if r["true_label"] == "malicious"]
    benign_results = [r for r in results if r["true_label"] == "benign"]

    def rate(results_subset, pred_key, target_label):
        n_sub = len(results_subset)
        if n_sub == 0:
            return None
        return sum(1 for r in results_subset if r[pred_key] == target_label) / n_sub

    def avg_conf(results_subset, conf_key):
        n_sub = len(results_subset)
        if n_sub == 0:
            return None
        return sum(r[conf_key] for r in results_subset) / n_sub

    # --- MALICIOUS-ONLY: same metrics/keys as before (detection rates -- higher is better) ---
    if malicious_results:
        n_m = len(malicious_results)
        n_flipped_m, n_recovered, n_broken = flip_counts_generic(
            malicious_results, "flipped_by_purification", "flip_direction",
        )
        n_flipped_clean_m, n_recovered_clean, n_broken_clean = flip_counts_generic(
            malicious_results, "flipped_clean_by_purification", "clean_flip_direction",
        )
        det_clean = rate(malicious_results, "pred_clean", "malicious")
        det_perturbed = rate(malicious_results, "pred_perturbed", "malicious")
        det_purified = rate(malicious_results, "pred_purified", "malicious")
        det_clean_purified = rate(malicious_results, "pred_clean_purified", "malicious")
        print_metrics(f"inference summary - MALICIOUS ONLY (purification={method})", {
            "n_samples": n_m,
            "purification_method": method,
            "detection_rate_clean": det_clean,
            "detection_rate_perturbed_no_purification": det_perturbed,
            "detection_rate_after_purification": det_purified,
            "detection_rate_delta_purified_minus_perturbed": det_purified - det_perturbed,
            "detection_rate_clean_after_purification_no_attack": det_clean_purified,
            "detection_rate_delta_clean_purified_minus_clean": det_clean_purified - det_clean,
            "avg_confidence_clean": avg_conf(malicious_results, "conf_clean"),
            "avg_confidence_perturbed": avg_conf(malicious_results, "conf_perturbed"),
            "avg_confidence_purified": avg_conf(malicious_results, "conf_purified"),
            "avg_confidence_clean_purified": avg_conf(malicious_results, "conf_clean_purified"),
            "n_flipped_by_purification": n_flipped_m,
            "n_recovered_benign_to_malicious": n_recovered,
            "n_broken_malicious_to_benign": n_broken,
            "n_flipped_clean_by_purification_no_attack": n_flipped_clean_m,
            "n_broken_clean_malicious_to_benign_no_attack": n_broken_clean,
        })

    # --- BENIGN-ONLY: false-positive framing (lower is better). ---
    if benign_results:
        n_b = len(benign_results)
        n_flipped_b, n_new_fp, n_fixed_fp = flip_counts_generic(
            benign_results, "flipped_by_purification", "flip_direction",
        )
        n_flipped_clean_b, n_new_fp_clean, n_fixed_fp_clean = flip_counts_generic(
            benign_results, "flipped_clean_by_purification", "clean_flip_direction",
        )
        fp_clean = rate(benign_results, "pred_clean", "malicious")
        fp_perturbed = rate(benign_results, "pred_perturbed", "malicious")
        fp_purified = rate(benign_results, "pred_purified", "malicious")
        fp_clean_purified = rate(benign_results, "pred_clean_purified", "malicious")
        print_metrics(f"inference summary - BENIGN ONLY (purification={method})", {
            "n_samples": n_b,
            "purification_method": method,
            "false_positive_rate_clean": fp_clean,
            "false_positive_rate_perturbed_no_purification": fp_perturbed,
            "false_positive_rate_after_purification": fp_purified,
            "false_positive_rate_delta_purified_minus_perturbed": fp_purified - fp_perturbed,
            "false_positive_rate_clean_after_purification_no_attack": fp_clean_purified,
            "false_positive_rate_delta_clean_purified_minus_clean": fp_clean_purified - fp_clean,
            "avg_confidence_clean": avg_conf(benign_results, "conf_clean"),
            "avg_confidence_perturbed": avg_conf(benign_results, "conf_perturbed"),
            "avg_confidence_purified": avg_conf(benign_results, "conf_purified"),
            "avg_confidence_clean_purified": avg_conf(benign_results, "conf_clean_purified"),
            "n_flipped_by_purification": n_flipped_b,
            "n_new_false_positives_from_purification": n_new_fp,
            "n_false_positives_fixed_by_purification": n_fixed_fp,
            "n_flipped_clean_by_purification_no_attack": n_flipped_clean_b,
            "n_new_false_positives_from_purification_no_attack": n_new_fp_clean,
        })

    # --- OVERALL: both classes combined, accuracy framing (higher is better) ---
    n = len(results)
    if n:
        n_flipped, n_flip_to_malicious, n_flip_to_benign = flip_counts_generic(
            results, "flipped_by_purification", "flip_direction",
        )
        n_flipped_clean, n_flip_to_malicious_clean, n_flip_to_benign_clean = flip_counts_generic(
            results, "flipped_clean_by_purification", "clean_flip_direction",
        )
        acc_clean = sum(1 for r in results if r["pred_clean"] == r["true_label"]) / n
        acc_perturbed = sum(1 for r in results if r["pred_perturbed"] == r["true_label"]) / n
        acc_purified = sum(1 for r in results if r["pred_purified"] == r["true_label"]) / n
        acc_clean_purified = sum(1 for r in results if r["pred_clean_purified"] == r["true_label"]) / n
        print_metrics(f"inference summary - OVERALL, both classes (purification={method})", {
            "n_samples": n,
            "n_malicious": len(malicious_results),
            "n_benign": len(benign_results),
            "purification_method": method,
            "accuracy_clean": acc_clean,
            "accuracy_perturbed_no_purification": acc_perturbed,
            "accuracy_after_purification": acc_purified,
            "accuracy_delta_purified_minus_perturbed": acc_purified - acc_perturbed,
            "accuracy_clean_after_purification_no_attack": acc_clean_purified,
            "accuracy_delta_clean_purified_minus_clean": acc_clean_purified - acc_clean,
            "avg_confidence_clean": avg_conf(results, "conf_clean"),
            "avg_confidence_perturbed": avg_conf(results, "conf_perturbed"),
            "avg_confidence_purified": avg_conf(results, "conf_purified"),
            "avg_confidence_clean_purified": avg_conf(results, "conf_clean_purified"),
            "n_flipped_by_purification": n_flipped,
            "n_flipped_to_malicious": n_flip_to_malicious,
            "n_flipped_to_benign": n_flip_to_benign,
            "n_flipped_clean_by_purification_no_attack": n_flipped_clean,
            "n_flipped_to_malicious_no_attack": n_flip_to_malicious_clean,
            "n_flipped_to_benign_no_attack": n_flip_to_benign_clean,
            "results_path": cfg.output.results_path,
        })


if __name__ == "__main__":
    main()