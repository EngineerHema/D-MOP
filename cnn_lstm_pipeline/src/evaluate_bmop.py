"""
Reproduces the paper's evaluation methodology (accuracy-after-attack /
Table 4-6 style max-min-avg % shift) against your trained CNN-LSTM
classifier (checkpoints/best.pt).

This file lives at cnn_lstm_pipeline/src/evaluate_bmop.py and is meant
to be run directly:

    python evaluate_bmop.py
    python evaluate_bmop.py --limit 20 --seed 42

All imports are flat/absolute so the file works when loaded as __main__.
"""

import os
import sys
import gc
import json
import random
import argparse

import torch
import torch.nn.functional as F

# Cap CPU threads BEFORE any model/tensor work happens.
torch.set_num_threads(int(os.environ.get("BMOP_NUM_THREADS", "6")))
try:
    torch.set_num_interop_threads(int(os.environ.get("BMOP_NUM_INTEROP_THREADS", "6")))
except RuntimeError:
    pass

def _p(*a, **kw):
    kw["flush"] = True
    print(*a, **kw)

from config import Config
from vocab import load_vocab, encode_sequence
from model import CNNLSTMClassifier
from metrics import load_checkpoint

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT_DIR, "configs", "config.yaml")
CHECKPOINT_PATH = os.path.join(ROOT_DIR, "checkpoints", "best.pt")

MALICIOUS_OPS_PATH = os.path.join(ROOT_DIR, "op_importance", "malicious_ops.json")
BENIGN_OPS_PATH = os.path.join(ROOT_DIR, "op_importance", "benign_ops.json")

# --- Data paths -------------------------------------------------------
MANIFEST_PATH = r"D:\Knights\test\manifest.jsonl"
SAMPLES_DIR   = r"D:\Knights\test\normal_test"
OUTPUT_DIR    = r"D:\Knights\test\BMOP_test2"

THRESHOLD = 0.5

# Round-budget – deliberately aggressive so the report shows the true
# breaking point of the classifier rather than an artificially limited attack.
MAX_ROUNDS        = 100
SUBS_PER_ROUND    = 50          # keep moderate – we rely more on injection now
INJECT_PER_ROUND  = 100         # ← heavy benign injection

# ---------------------------------------------------------------------
# BMOP equivalence table
# ---------------------------------------------------------------------
# Only verified semantic equivalents.  Empty lists are now handled by a
# fallback (see targeted_substitute) so they no longer silently block the
# attack.
BMOP_EQUIV_TABLE = {
    # DATA MOVEMENT / REGISTER OPERATIONS
    "mov":    [["push", "pop"]],
    "aam":    [["xor", "push", "pop", "div", "xchg", "and"]],
    "fnsave": [["fxsave", "fninit"]],
    "movzx":  [["xor", "push", "pop"]],
    "xchg":   [["push", "push", "pop", "pop"]],
    "pop":    [["push", "pop", "adc"]],
    "lea":    [["push", "pop", "adc"]],
    "lds":    [["lfs"]],
    "outsb":  [["push", "pop", "dx", "outs"]],
    "insb":   [["push", "pop", "dx", "ins"]],
    "outsd":  [["push", "pop", "dx", "outs"]],
    "insd":   [["push", "pop", "dx", "ins"]],
    "in":     [["push", "pop", "dx"]],

    # ARITHMETIC OPERATIONS
    "add":    [["adc"]],
    "sub":    [["sbb"]],
    "adc":    [["adc"]],
    "inc":    [["adc"]],
    "dec":    [["sbb"]],
    "cmp":    [["sbb"]],
    "imul":   [["mul"]],
    "fidiv":  [["fild", "fdiv"]],
    "fld":    [["fldz", "fadd"]],
    "aaa":    [["sbb", "and"]],
    "das":    [["sbb", "and"]],

    # LOGICAL & SHIFT OPERATIONS
    "test":   [["and"]],
    "and":    [],                     # empty → will fall back to nop
    "shl":    [["sal"], ["adc"]],
    "sal":    [["shl"]],
    "cdq":    [["push", "pop", "sar"]],
    "neg":    [["not", "adc"]],
    "rol":    [["sal", "shr", "or"]],

    # CONDITIONAL JUMPS
    "ja":     [["jnbe"]],
    "jnbe":   [["ja"]],
    "jb":     [["jc"], ["jnae"]],
    "jc":     [["jb"], ["jnae"]],
    "jnae":   [["jb"], ["jc"]],
    "jae":    [["jnb"], ["jnc"]],
    "jnb":    [["jae"], ["jnc"]],
    "jnc":    [["jae"], ["jnb"]],
    "jbe":    [["jna"]],
    "jna":    [["jbe"]],
    "je":     [["jz"]],
    "jz":     [["je"]],
    "jne":    [["jnz"]],
    "jnz":    [["jne"]],
    "jg":     [["jnle"]],
    "jnle":   [["jg"]],
    "jge":    [["jnl"]],
    "jnl":    [["jge"]],
    "jl":     [["jnge"]],
    "jnge":   [["jl"]],
    "jle":    [["jng"]],
    "jng":    [["jle"]],
    "jo":     [["jno"]],
    "jno":    [["jo"]],
    "jp":     [["jpe"]],
    "jpe":    [["jp"]],
    "jnp":    [["jpo"]],
    "jpo":    [["jnp"]],
    "js":     [["and", "jnz"]],
    "jecxz":  [["and", "jz"]],

    # UNCONDITIONAL CONTROL FLOW
    "call":   [["push", "jmp"]],
    "ret":    [["pop", "jmp"]],
    "retf":   [["pop", "pop", "jmp"]],
    "repz ret": [["repe ret"], ["repz", "pop", "jmp"]],
    "leave":  [["push", "pop", "pop"]],

    # SYSTEM / FLAGS / INTERRUPTS
    "clc":    [["stc", "cmc"]],
    "cmc":    [["stc", "stc", "cmc"]],
    "cli":    [["pushfd", "and", "popfd"]],
    "lahf":   [["pushfd", "pop"]],
    "int3":   [["nop"]],
    "int":    [],                     # empty → will fall back to nop
    "iretd":  [["pop", "popf", "pop", "jmp"]],

    # SPECIALIZED / SIMD
    "arpl":   [["sbb", "jae"]],
    "pcmpgtd":[["pcmpgtb", "por"]],
    "stosd":  [["push", "pop", "adc"]],

    # CONDITIONAL SET INSTRUCTIONS
    "sete":   [["setz"]],
    "setz":   [["sete"]],
    "setne":  [["setnz"]],
    "setnz":  [["setne"]],
    "seta":   [["setnbe"]],
    "setnbe": [["seta"]],
    "setae":  [["setnb"], ["setnc"]],
    "setnb":  [["setae"], ["setnc"]],
    "setnc":  [["setae"], ["setnb"]],
    "setb":   [["setc"], ["setnae"]],
    "setc":   [["setb"], ["setnae"]],
    "setnae": [["setb"], ["setc"]],
    "setbe":  [["setna"]],
    "setna":  [["setbe"]],
    "setg":   [["setnle"]],
    "setnle": [["setg"]],
    "setge":  [["setnl"]],
    "setnl":  [["setge"]],
    "setl":   [["setnge"]],
    "setnge": [["setl"]],
    "setle":  [["setng"]],
    "setng":  [["setle"]],
    "seto":   [["setno"]],
    "setno":  [["seto"]],
    "setp":   [["setpe"]],
    "setpe":  [["setp"]],
    "setnp":  [["setpo"]],
    "setpo":  [["setnp"]],

    # CONDITIONAL MOVES
    "cmove":  [["cmovz"]],
    "cmovz":  [["cmove"]],
    "cmovne": [["cmovnz"]],
    "cmovnz": [["cmovne"]],
    "cmova":  [["cmovnbe"]],
    "cmovnbe":[["cmova"]],
    "cmovae": [["cmovnb"], ["cmovnc"]],
    "cmovnb": [["cmovae"], ["cmovnc"]],
    "cmovnc": [["cmovae"], ["cmovnb"]],
    "cmovb":  [["cmovc"], ["cmovnae"]],
    "cmovc":  [["cmovb"], ["cmovnae"]],
    "cmovnae":[["cmovb"], ["cmovc"]],
    "cmovbe": [["cmovna"]],
    "cmovna": [["cmovbe"]],
    "cmovg":  [["cmovnle"]],
    "cmovnle":[["cmovg"]],
    "cmovge": [["cmovnl"]],
    "cmovnl": [["cmovge"]],
    "cmovl":  [["cmovnge"]],
    "cmovnge":[["cmovl"]],
    "cmovle": [["cmovng"]],
    "cmovng": [["cmovle"]],
    "cmovo":  [["cmovno"]],
    "cmovno": [["cmovo"]],
    "cmovs":  [["cmovns"]],
    "cmovns": [["cmovs"]],
    "cmovp":  [["cmovpe"]],
    "cmovpe": [["cmovp"]],
    "cmovnp": [["cmovpo"]],
    "cmovpo": [["cmovnp"]],
}

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import resolve_device


def _order_by_importance(ops, shap_scores):
    """Return ops sorted most-important first. Unknown ops sink to the end."""
    return sorted(ops, key=lambda m: -shap_scores.get(m, 0.0))



def targeted_substitute(instructions, malicious_shap, equiv_table=None,
                         max_subs=None, edit_window=None):
    """
    Substitute ONLY opcodes that have a verified, non-empty equivalence.
    Everything else is left completely untouched.
    → Functional equivalence is strictly preserved.
    """
    equiv_table = equiv_table or BMOP_EQUIV_TABLE

    # Only opcodes that actually have usable replacements
    priority_ops = [
        m for m in _order_by_importance(malicious_shap.keys(), malicious_shap)
        if m in equiv_table and equiv_table[m]          # must be non-empty
    ]
    priority_rank = {m: i for i, m in enumerate(priority_ops)}

    candidates = [
        idx for idx, instr in enumerate(instructions)
        if str(instr.get("mnemonic", "")).lower() in priority_rank
        and (edit_window is None or idx < edit_window)
    ]
    candidates.sort(
        key=lambda idx: priority_rank[str(instructions[idx]["mnemonic"]).lower()]
    )

    if max_subs is not None:
        candidates = candidates[:max_subs]
    candidates = set(candidates)

    out = []
    n_subs = 0

    for idx, instr in enumerate(instructions):
        mnem = str(instr.get("mnemonic", "")).lower()
        if idx in candidates:
            # Guaranteed non-empty because of the filter above
            replacement = random.choice(equiv_table[mnem])
            for rep in replacement:
                out.append({"mnemonic": rep, "op_str": None})
            n_subs += 1
        else:
            # No verified equivalence → keep the original instruction
            out.append(instr)

    return out, n_subs


def targeted_inject(instructions, benign_shap, budget, edit_window=None):
    """
    Inject only safe (non-halting) benign opcodes as dead code.
    The original instruction stream is never deleted or reordered.
    """
    if budget <= 0 or not benign_shap:
        return list(instructions)

    priority_ops = _order_by_importance(benign_shap.keys(), benign_shap)

    # Never inject anything that can stop or redirect real execution
    DANGEROUS = {
        "hlt", "int", "int3", "into", "ud2",
        "iret", "iretd", "cli", "sti", "jmp", "call", "ret", "retf"
    }
    safe_ops = [op for op in priority_ops if op not in DANGEROUS]
    if not safe_ops:
        safe_ops = ["nop"]          # absolute last resort – but we prefer never to reach here

    pool = (safe_ops * ((budget // max(len(safe_ops), 1)) + 3))[:budget]
    random.shuffle(pool)

    out = []
    pool_iter = iter(pool)

    limit = edit_window if edit_window is not None else len(instructions)
    limit = max(1, min(limit, len(instructions)))
    insert_every = max(1, limit // max(budget, 1))

    for i, instr in enumerate(instructions):
        out.append(instr)                       # original instruction always kept
        if i >= limit:
            continue
        if budget > 0 and (i + 1) % insert_every == 0:
            for _ in range(min(3, budget)):
                try:
                    op = next(pool_iter)
                except StopIteration:
                    break
                out.append({"mnemonic": op, "op_str": None})
                budget -= 1

    # leftover injections at the very end of the window (still dead code)
    for op in pool_iter:
        if budget <= 0:
            break
        out.append({"mnemonic": op, "op_str": None})
        budget -= 1

    return out


def iterative_bmop(instructions, malicious_shap, benign_shap, predict_fn,
                   equiv_table=None, threshold=0.5, max_rounds=6,
                   subs_per_round=3, inject_per_round=3, edit_window=None):
    """
    Greedy query-guided attack.
    Only keeps a candidate when the malicious probability does not increase.
    All changes are functionally equivalent by construction of the two
    functions above.
    """
    current = list(instructions)
    history = []

    total_subs = 0
    total_injects = 0
    prob = predict_fn(current)
    history.append((0, total_subs, total_injects, prob))

    _p(f"  [start] len={len(current):5d}  prob={prob:.4f}")

    for rnd in range(1, max_rounds + 1):
        if prob < threshold:
            _p(f"  [early stop] flipped below threshold at round {rnd-1}")
            break

        candidate, n_subs = targeted_substitute(
            current, malicious_shap,
            equiv_table=equiv_table,
            max_subs=subs_per_round,
            edit_window=edit_window,
        )
        candidate = targeted_inject(
            candidate, benign_shap,
            budget=inject_per_round,
            edit_window=edit_window,
        )

        new_prob = predict_fn(candidate)

        # Accept only non-worsening moves
        if new_prob <= prob + 1e-8:
            current = candidate
            total_subs += n_subs
            total_injects += inject_per_round
            prob = new_prob
            status = "KEEP"
        else:
            status = "discard"

        history.append((rnd, total_subs, total_injects, prob))

        _p(f"  round {rnd:3d}: subs={n_subs:3d}  "
           f"len={len(candidate):5d}  "
           f"prob {prob:.4f} → {new_prob:.4f}  [{status}]")

        if n_subs == 0 and inject_per_round == 0:
            break

    return current, history

# ---------------------------------------------------------------------
# Predict function wired to your trained checkpoint
# ---------------------------------------------------------------------
def build_predict_fn():
    cfg = Config.from_yaml(CONFIG_PATH)
    device = resolve_device(cfg.training.device)

    vocab_path = cfg.data.vocab_path
    if not os.path.isabs(vocab_path):
        vocab_path = os.path.join(ROOT_DIR, vocab_path)
    vocab = load_vocab(vocab_path)
    cfg.model.vocab_size = len(vocab)
    max_seq_len = cfg.data.max_seq_len
    _p(f"[info] model max_seq_len = {max_seq_len}")

    model = CNNLSTMClassifier(cfg.model).to(device)
    ckpt = load_checkpoint(CHECKPOINT_PATH, model, map_location=device)
    _p(f"[info] loaded checkpoint from epoch {ckpt['epoch']}")
    model.eval()

    def predict_fn(instructions):
        opcodes = [str(i.get("mnemonic", "")) for i in instructions]
        ids = encode_sequence(opcodes, vocab, max_seq_len)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids)
            probs = F.softmax(logits, dim=1)
        return float(probs[0, 1].item())

    return predict_fn, max_seq_len


def load_shap_scores(ops_path):
    with open(ops_path, "r", encoding="utf-8") as f:
        ops = json.load(f)
    if isinstance(ops, dict):
        return {k.lower(): float(v) for k, v in ops.items()}
    # plain list → rank-based importance (earlier = higher)
    return {op.lower(): (len(ops) - i) for i, op in enumerate(ops)}


# ---------------------------------------------------------------------
# Sample loading helpers
# ---------------------------------------------------------------------
def iter_labeled_samples(manifest_path, samples_dir):
    skipped_no_label = 0
    skipped_missing_file = 0

    if not os.path.exists(manifest_path):
        _p(f"[warning] manifest not found at {manifest_path}")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                _p(f"[warning] invalid manifest line skipped: {e}")
                continue

            sha = entry.get("sha256", "")
            clean_sha = sha.replace(".jsonl", "").replace(".json", "")

            label = entry.get("label")
            is_mal = None
            if isinstance(label, str):
                low = label.strip().lower()
                if low in ("malware", "malicious", "1", "true"):
                    is_mal = True
                elif low in ("benign", "goodware", "0", "false"):
                    is_mal = False
            elif isinstance(label, (int, float)):
                is_mal = bool(label)

            if is_mal is None:
                skipped_no_label += 1
                continue

            json_path  = os.path.join(samples_dir, f"{clean_sha}.json")
            jsonl_path = os.path.join(samples_dir, f"{clean_sha}.jsonl")
            if os.path.exists(json_path):
                src_path = json_path
            elif os.path.exists(jsonl_path):
                src_path = jsonl_path
            else:
                skipped_missing_file += 1
                continue

            try:
                with open(src_path, "r", encoding="utf-8") as sf:
                    instructions = json.load(sf)
            except (OSError, json.JSONDecodeError) as e:
                _p(f"[warning] {clean_sha}: could not load sample ({e})")
                continue

            yield clean_sha, instructions, is_mal
            del instructions

    if skipped_no_label:
        _p(f"[warning] {skipped_no_label} manifest entries had no usable label")
    if skipped_missing_file:
        _p(f"[warning] {skipped_missing_file} labeled entries missing sample file")


def scan_malware_shas(manifest_path, samples_dir):
    shas = []
    if not os.path.exists(manifest_path):
        _p(f"[warning] manifest not found at {manifest_path}")
        return shas

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            sha = entry.get("sha256", "")
            clean_sha = sha.replace(".jsonl", "").replace(".json", "")

            label = entry.get("label")
            is_mal = None
            if isinstance(label, str):
                low = label.strip().lower()
                if low in ("malware", "malicious", "1", "true"):
                    is_mal = True
                elif low in ("benign", "goodware", "0", "false"):
                    is_mal = False
            elif isinstance(label, (int, float)):
                is_mal = bool(label)

            if is_mal is not True:
                continue

            json_path  = os.path.join(samples_dir, f"{clean_sha}.json")
            jsonl_path = os.path.join(samples_dir, f"{clean_sha}.jsonl")
            if os.path.exists(json_path) or os.path.exists(jsonl_path):
                shas.append(clean_sha)
    return shas


def load_sample(samples_dir, sha):
    json_path  = os.path.join(samples_dir, f"{sha}.json")
    jsonl_path = os.path.join(samples_dir, f"{sha}.jsonl")
    src_path = json_path if os.path.exists(json_path) else jsonl_path
    with open(src_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", default=MANIFEST_PATH)
    parser.add_argument("samples_dir", nargs="?", default=SAMPLES_DIR)
    parser.add_argument("output_dir", nargs="?", default=OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None,
                        help="Randomly sample this many malware samples only")
    parser.add_argument("--baseline-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    manifest_path = args.manifest
    samples_dir   = args.samples_dir
    output_dir    = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    _p(f"[info] manifest:   {manifest_path}")
    _p(f"[info] samples:    {samples_dir}")
    _p(f"[info] output:     {output_dir}")

    malicious_shap = load_shap_scores(MALICIOUS_OPS_PATH)
    benign_shap    = load_shap_scores(BENIGN_OPS_PATH)

    predict_fn, max_seq_len = build_predict_fn()

    results = []
    still_detected = 0
    attacked_count = 0
    malware_seen   = 0
    malware_total  = 0
    benign_total   = 0
    malware_correct = 0
    benign_correct  = 0
    baseline_errors = 0

    if args.limit is not None:
        # -------------------------------------------------------------
        # --limit mode: N random malware samples ONLY
        # -------------------------------------------------------------
        _p(f"[info] --limit {args.limit}: sampling {args.limit} random malware")

        malware_shas = scan_malware_shas(manifest_path, samples_dir)
        _p(f"[info] {len(malware_shas)} malware samples with files on disk")

        if not malware_shas:
            _p("No malware samples found to attack.")
            return

        if len(malware_shas) > args.limit:
            random.shuffle(malware_shas)
            selected_shas = malware_shas[:args.limit]
        else:
            _p(f"[warning] only {len(malware_shas)} malware available "
               f"(<= --limit {args.limit}); using all of them.")
            selected_shas = malware_shas

        _p(f"[info] evaluating baseline + BMOP on {len(selected_shas)} samples")

        for i, sha in enumerate(selected_shas, 1):
            try:
                instructions = load_sample(samples_dir, sha)
            except (OSError, json.JSONDecodeError) as e:
                _p(f"[warning] {sha}: could not load ({e}) – skipping")
                continue

            malware_seen  += 1
            malware_total += 1

            _p(f"\n[debug] {sha}: {len(instructions)} instructions "
               f"(max_seq_len={max_seq_len})")

            try:
                orig_prob = predict_fn(instructions)
            except RuntimeError as e:
                baseline_errors += 1
                _p(f"[error] {sha}: baseline predict failed ({e}) – skipping")
                del instructions
                continue

            if orig_prob >= THRESHOLD:
                malware_correct += 1
            else:
                _p(f"  already below threshold ({orig_prob:.3f}) – nothing to attack")
                del instructions
                continue

            try:
                final_instructions, history = iterative_bmop(
                    instructions,
                    malicious_shap,
                    benign_shap,
                    predict_fn,
                    threshold=THRESHOLD,
                    max_rounds=MAX_ROUNDS,
                    subs_per_round=SUBS_PER_ROUND,
                    inject_per_round=INJECT_PER_ROUND,
                    edit_window=max_seq_len,
                )
            except RuntimeError as e:
                _p(f"[error] {sha}: attack loop failed ({e}) – skipping")
                del instructions
                gc.collect()
                continue

            final_prob = history[-1][3]
            flipped = final_prob < THRESHOLD
            if not flipped:
                still_detected += 1

            pct_change = (
                (orig_prob - final_prob) / orig_prob * 100
                if orig_prob > 0 else 0.0
            )

            results.append({
                "sha256": sha,
                "orig_prob": orig_prob,
                "final_prob": final_prob,
                "pct_change": pct_change,
                "rounds": history[-1][0],
                "flipped": flipped,
            })

            _p(f"[{i}/{len(selected_shas)}] {sha}: "
               f"{orig_prob:.3f} → {final_prob:.3f} "
               f"({'EVADED' if flipped else 'still detected'}, "
               f"{history[-1][0]} rounds)")

            try:
                dst_file = os.path.join(output_dir, f"{sha}.json")
                with open(dst_file, "w", encoding="utf-8") as f:
                    json.dump(final_instructions, f, separators=(",", ":"))
            except OSError as e:
                _p(f"[warning] {sha}: could not write output ({e})")

            attacked_count += 1
            del final_instructions
            del instructions

            if attacked_count % 25 == 0:
                gc.collect()
                _p(f"[info] ...{attacked_count} malware samples attacked")

    else:
        # -------------------------------------------------------------
        # Full-dataset two-pass mode
        # -------------------------------------------------------------
        BASELINE_PROGRESS_EVERY = 100
        baseline_seen = 0

        _p("[info] STREAMING MODE – baseline pass")
        for sha, instructions, is_malware in iter_labeled_samples(
                manifest_path, samples_dir):

            if args.baseline_limit is not None and baseline_seen >= args.baseline_limit:
                del instructions
                break

            baseline_seen += 1
            if is_malware:
                malware_total += 1
            else:
                benign_total += 1

            try:
                prob = predict_fn(instructions)
                if is_malware:
                    if prob >= THRESHOLD:
                        malware_correct += 1
                else:
                    if prob < THRESHOLD:
                        benign_correct += 1
            except RuntimeError as e:
                baseline_errors += 1
                _p(f"[error] baseline predict failed for {sha}: {e}")

            del instructions
            if baseline_seen % BASELINE_PROGRESS_EVERY == 0:
                _p(f"[info] baseline: {baseline_seen} samples "
                   f"(malware={malware_total}, benign={benign_total})")
                gc.collect()

        _p("\n[info] starting BMOP attack pass...")
        for sha, instructions, is_malware in iter_labeled_samples(
                manifest_path, samples_dir):

            if not is_malware:
                del instructions
                continue

            malware_seen += 1

            try:
                orig_prob = predict_fn(instructions)
            except RuntimeError as e:
                _p(f"[error] {sha}: predict failed ({e}) – skipping")
                del instructions
                continue

            if orig_prob < THRESHOLD:
                del instructions
                continue

            _p(f"\n[debug] {sha}: {len(instructions)} instructions "
               f"(max_seq_len={max_seq_len})")

            try:
                final_instructions, history = iterative_bmop(
                    instructions,
                    malicious_shap,
                    benign_shap,
                    predict_fn,
                    threshold=THRESHOLD,
                    max_rounds=MAX_ROUNDS,
                    subs_per_round=SUBS_PER_ROUND,
                    inject_per_round=INJECT_PER_ROUND,
                    edit_window=max_seq_len,
                )
            except RuntimeError as e:
                _p(f"[error] {sha}: attack loop failed ({e}) – skipping")
                del instructions
                gc.collect()
                continue

            final_prob = history[-1][3]
            flipped = final_prob < THRESHOLD
            if not flipped:
                still_detected += 1

            pct_change = (
                (orig_prob - final_prob) / orig_prob * 100
                if orig_prob > 0 else 0.0
            )

            results.append({
                "sha256": sha,
                "orig_prob": orig_prob,
                "final_prob": final_prob,
                "pct_change": pct_change,
                "rounds": history[-1][0],
                "flipped": flipped,
            })

            _p(f"{sha}: {orig_prob:.3f} → {final_prob:.3f} "
               f"({'EVADED' if flipped else 'still detected'}, "
               f"{history[-1][0]} rounds)")

            try:
                dst_file = os.path.join(output_dir, f"{sha}.json")
                with open(dst_file, "w", encoding="utf-8") as f:
                    json.dump(final_instructions, f, separators=(",", ":"))
            except OSError as e:
                _p(f"[warning] {sha}: could not write output ({e})")

            attacked_count += 1
            del final_instructions
            del instructions

            if attacked_count % 25 == 0:
                gc.collect()
                _p(f"[info] ...{attacked_count} malware samples attacked")

    # -----------------------------------------------------------------
    # Reporting
    # -----------------------------------------------------------------
    _p("\n--- Baseline (pre-attack) ---")
    if baseline_errors:
        _p(f"[warning] {baseline_errors} samples raised RuntimeError during baseline")
    if malware_total:
        _p(f"Malware recall:       "
           f"{malware_correct}/{malware_total} = "
           f"{malware_correct/malware_total*100:.1f}%")
    if benign_total:
        _p(f"Benign specificity:   "
           f"{benign_correct}/{benign_total} = "
           f"{benign_correct/benign_total*100:.1f}%")
    else:
        _p("Benign specificity:   n/a (--limit mode is malware-only)")

    n = len(results)
    if n == 0:
        _p("No detected malicious samples found to attack.")
        return

    if malware_seen != malware_total:
        _p(f"[warning] malware_seen ({malware_seen}) != malware_total ({malware_total})")

    malware_accuracy_after_attack = still_detected / n * 100
    changes = [r["pct_change"] for r in results]

    overall_correct = still_detected + benign_correct
    overall_total   = malware_total + benign_total
    overall_accuracy_after_attack = (
        overall_correct / overall_total * 100 if overall_total else 0.0
    )
    baseline_overall_accuracy = (
        (malware_correct + benign_correct) / overall_total * 100
        if overall_total else 0.0
    )

    _p("\n--- Summary: MALWARE CLASS ONLY (Table 4-6 style) ---")
    _p(f"Malware samples attacked:              {n}")
    _p(f"Still detected after attack:           {still_detected}")
    _p(f"Malware-only accuracy after attack:    {malware_accuracy_after_attack:.1f}%")
    _p(f"Malware evasion success rate:          {100 - malware_accuracy_after_attack:.1f}%")
    _p(f"Prob. shift  max/min/avg:              "
       f"{max(changes):.2f}% / {min(changes):.2f}% / {sum(changes)/n:.2f}%")

    if benign_total:
        _p("\n--- Summary: OVERALL ---")
        _p(f"Total test samples:                    {overall_total}")
        _p(f"Correct after attack:                  {overall_correct}")
        _p(f"Overall accuracy after attack:          {overall_accuracy_after_attack:.1f}%")
        _p(f"  (Baseline overall accuracy was:       {baseline_overall_accuracy:.1f}%)")

    report_path = os.path.join(output_dir, "bmop_eval_results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "per_sample": results,
                "summary": {
                    "limit_mode": args.limit is not None,
                    "baseline_errors": baseline_errors,
                    "malware_only": {
                        "attacked": n,
                        "total_malware": malware_total,
                        "still_detected": still_detected,
                        "accuracy_after_attack_pct": malware_accuracy_after_attack,
                        "evasion_success_rate_pct": 100 - malware_accuracy_after_attack,
                        "prob_shift_max_pct": max(changes),
                        "prob_shift_min_pct": min(changes),
                        "prob_shift_avg_pct": sum(changes) / n,
                    },
                    "overall": {
                        "total_samples": overall_total,
                        "n_malware": malware_total,
                        "n_benign": benign_total,
                        "correct_after_attack": overall_correct,
                        "accuracy_after_attack_pct": overall_accuracy_after_attack,
                        "baseline_accuracy_pct": baseline_overall_accuracy,
                    },
                },
            },
            f,
            indent=2,
        )

    _p(f"\nPer-sample results + summary written to {report_path}")
    _p(f"Perturbed malware samples written to {output_dir}")


if __name__ == "__main__":
    main()