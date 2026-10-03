#!/usr/bin/env python3
"""
Clean-input side effects from table_*.jsonl / inference results.
Uses pred_clean vs pred_clean_purified (no GPU).

  python tabulate_clean_side_effects.py --logs-dir logs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def is_mal(v) -> bool:
    return str(v).lower() in ("malicious", "1", "malware")


def is_ben(v) -> bool:
    return str(v).lower() in ("benign", "0")


def summarize(path: Path):
    rows = [json.loads(l) for l in path.open() if l.strip()]
    if not rows or "pred_clean_purified" not in rows[0]:
        return None
    mal = [r for r in rows if is_mal(r.get("true_label"))]
    ben = [r for r in rows if is_ben(r.get("true_label"))]
    n = len(rows)
    key = "pred_clean_purified"

    def acc(field):
        return sum(
            (is_mal(r["true_label"]) and is_mal(r.get(field)))
            or (is_ben(r["true_label"]) and not is_mal(r.get(field)))
            for r in rows
        ) / n

    return {
        "n": n,
        "acc_clean": acc("pred_clean") if "pred_clean" in rows[0] else None,
        "acc_clean_purified": acc(key),
        "det_clean_purified": (
            sum(is_mal(r.get(key)) for r in mal) / len(mal) if mal else 0.0
        ),
        "fpr_clean_purified": (
            sum(is_mal(r.get(key)) for r in ben) / len(ben) if ben else 0.0
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", type=Path, default=Path("logs"))
    args = ap.parse_args()

    files = sorted(args.logs_dir.glob("table_*.jsonl"))
    if not files:
        files = sorted(args.logs_dir.glob("*.jsonl"))

    hdr = f"{'file':<28} {'n':>5} {'acc_clean':>9} {'acc_c_pur':>9} {'det_c_pur':>9} {'fpr_c_pur':>9}"
    print(hdr)
    lines = [hdr]
    for p in files:
        s = summarize(p)
        if s is None:
            print(f"{p.name:<28} (skip)")
            continue
        ac = f"{s['acc_clean']:.4f}" if s["acc_clean"] is not None else "n/a"
        line = (
            f"{p.name:<28} {s['n']:5d} {ac:>9} {s['acc_clean_purified']:9.4f} "
            f"{s['det_clean_purified']:9.4f} {s['fpr_clean_purified']:9.4f}"
        )
        print(line)
        lines.append(line)

    out = args.logs_dir / "clean_side_effects.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()