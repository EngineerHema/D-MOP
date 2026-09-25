#!/usr/bin/env python3
"""
Build paper figures from inference JSONL logs (no hard-coded metrics).

Usage (from purification/):
  python make_paper_figures.py
  python make_paper_figures.py --logs-dir logs --out-dir figures

Expects files like:
  logs/table_bmop_rs.jsonl
  logs/table_bmop_vae.jsonl
  logs/table_bmop_esc.jsonl
  logs/table_bmop_disc.jsonl
  logs/table_bmop_disc_rs.jsonl
  logs/table_bmop_vae_rs.jsonl
  logs/table_bmop_dae.jsonl
  logs/table_ga_rs.jsonl  logs/table_ga_vae.jsonl  logs/table_ga_esc.jsonl
  logs/table_rl_rs.jsonl  logs/table_rl_vae.jsonl  logs/table_rl_esc.jsonl
  logs/sweep_u070_c095.jsonl ... (optional, for Fig 3)

Each line: JSON with true_label, pred_purified (or pred_final), optionally pred_perturbed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


# ---------------------------------------------------------------------------
# Metrics from JSONL
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> List[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _pred_key(rows: List[dict], prefer: str = "purified") -> str:
    """Prefer pred_purified; fall back to pred_final if needed."""
    if not rows:
        return "pred_purified"
    if prefer == "purified" and "pred_purified" in rows[0]:
        return "pred_purified"
    if "pred_final" in rows[0]:
        return "pred_final"
    if "pred_purified" in rows[0]:
        return "pred_purified"
    raise KeyError(f"No pred_purified/pred_final in {list(rows[0].keys())[:12]}")


def summarize(
    path: Path,
    pred_field: Optional[str] = None,
) -> Optional[Dict[str, float]]:
    if not path.is_file():
        return None
    rows = load_rows(path)
    if not rows:
        return None

    key = pred_field or _pred_key(rows)
    mal = [r for r in rows if str(r.get("true_label", "")).lower() in ("malicious", "1", "malware")]
    ben = [r for r in rows if str(r.get("true_label", "")).lower() in ("benign", "0")]

    def is_mal(pred: Any) -> bool:
        s = str(pred).lower()
        return s in ("malicious", "1", "malware")

    def is_correct(r: dict, field: str) -> bool:
        t = str(r.get("true_label", "")).lower()
        p = str(r.get(field, "")).lower()
        if t in ("malicious", "1", "malware"):
            return is_mal(p)
        return not is_mal(p)

    n = len(rows)
    n_mal, n_ben = len(mal), len(ben)
    det = sum(1 for r in mal if is_mal(r.get(key))) / n_mal if n_mal else 0.0
    fpr = sum(1 for r in ben if is_mal(r.get(key))) / n_ben if n_ben else 0.0
    acc = sum(1 for r in rows if is_correct(r, key)) / n if n else 0.0

    # no-defense baseline from same file if present
    det_pert = fpr_pert = acc_pert = None
    if rows and "pred_perturbed" in rows[0]:
        det_pert = sum(1 for r in mal if is_mal(r.get("pred_perturbed"))) / n_mal if n_mal else 0.0
        fpr_pert = sum(1 for r in ben if is_mal(r.get("pred_perturbed"))) / n_ben if n_ben else 0.0
        acc_pert = sum(1 for r in rows if is_correct(r, "pred_perturbed")) / n if n else 0.0

    return {
        "n": float(n),
        "n_mal": float(n_mal),
        "n_ben": float(n_ben),
        "det": det,
        "fpr": fpr,
        "acc": acc,
        "det_perturbed": det_pert if det_pert is not None else float("nan"),
        "fpr_perturbed": fpr_pert if fpr_pert is not None else float("nan"),
        "acc_perturbed": acc_pert if acc_pert is not None else float("nan"),
        "path": str(path),
    }


def find_first(logs: Path, names: List[str]) -> Optional[Path]:
    for n in names:
        p = logs / n
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Fig 1 — system diagram (no data dependency)
# ---------------------------------------------------------------------------

def fig1_system(out: Path) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(10, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.3)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=9):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.5,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arr(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#333", lw=1.4),
        )

    box(0.2, 3.4, 1.8, 1.0, "Clean opcode\nsequence $x$", "#F1F3F4", "#5F6368")
    box(2.4, 3.4, 1.8, 1.0, "Adversary\n(BMOP / GA / RL)", "#FCE8E6", "#D93025")
    box(4.6, 3.4, 1.8, 1.0, "Attacked\nsequence $x'$", "#FCE8E6", "#D93025")
    arr(2.0, 3.9, 2.4, 3.9)
    arr(4.2, 3.9, 4.6, 3.9)

    box(7.0, 4.0, 2.2, 0.9, "Randomized\nsmoothing (RS)", "#E6F4EA", "#188038")
    box(7.0, 2.6, 2.2, 0.9, "Uncertain\nbenign?", "#FEF7E0", "#F9AB00")
    box(9.6, 2.6, 2.1, 0.9, "VAE purify\n+ RS revote", "#E8F0FE", "#1A73E8")
    box(9.6, 4.0, 2.1, 0.9, "Final label\n$\\hat{y}$", "#E6F4EA", "#188038")
    arr(6.4, 3.9, 7.0, 4.45)
    arr(8.1, 4.0, 8.1, 3.5)
    arr(9.2, 3.05, 9.6, 3.05)
    arr(10.65, 3.5, 10.65, 4.0)

    ax.text(8.1, 2.35, "yes (conf $< u$)", ha="center", fontsize=7, color="#5F6368")
    ax.text(10.85, 3.55, "if conf $\\geq c$:\noverride to mal", ha="left", fontsize=7, color="#5F6368")
    ax.text(7.0, 5.05, "rs_escalate_vae cascade", fontsize=11, fontweight="bold")

    box(0.2, 0.55, 2.0, 0.85, "VAE / DAE\nonly", "#E8F0FE", "#1A73E8", 8)
    box(2.5, 0.55, 2.0, 0.85, "Discrete\ndiffusion", "#E8F0FE", "#1A73E8", 8)
    box(4.8, 0.55, 2.0, 0.85, "RS only", "#E6F4EA", "#188038", 8)
    box(7.1, 0.55, 2.2, 0.85, "VAE then RS\n(always-on)", "#FEF7E0", "#F9AB00", 8)
    ax.text(0.2, 1.55, "Compared always-on baselines", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out / "fig1_system.pdf", bbox_inches="tight")
    fig.savefig(out / "fig1_system.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out / 'fig1_system.pdf'}")


# ---------------------------------------------------------------------------
# Fig 2 — recovery vs FPR (from BMOP jsonl)
# ---------------------------------------------------------------------------

BMOP_CANDIDATES = {
    "No defense": None,  # filled from any file's pred_perturbed
    "Discrete diff": ["table_bmop_disc.jsonl", "table_bmop_discrete.jsonl"],
    "RS only": ["table_bmop_rs.jsonl"],
    "Discrete + RS": ["table_bmop_disc_rs.jsonl", "table_bmop_discrete_rs.jsonl"],
    "VAE only": ["table_bmop_vae.jsonl"],
    "DAE only": ["table_bmop_dae.jsonl"],
    "VAE + RS": ["table_bmop_vae_rs.jsonl"],
    "RS → VAE (cascade)": ["table_bmop_esc.jsonl", "table_bmop_escalate.jsonl"],
}

STYLE = {
    "No defense": ("o", "#9AA0A6"),
    "Discrete diff": ("s", "#A142F4"),
    "RS only": ("D", "#188038"),
    "Discrete + RS": ("P", "#12B5CB"),
    "VAE only": ("^", "#1A73E8"),
    "DAE only": ("^", "#174EA6"),
    "VAE + RS": ("v", "#D93025"),
    "RS → VAE (cascade)": ("*", "#F9AB00"),
}


def fig2_scatter(logs: Path, out: Path) -> None:
    series: List[Tuple[str, float, float]] = []
    baseline_from = None

    for name, files in BMOP_CANDIDATES.items():
        if name == "No defense":
            continue
        if not files:
            continue
        p = find_first(logs, files)
        if p is None:
            print(f"[skip] Fig2 missing {name}: {files}")
            continue
        s = summarize(p)
        if s is None:
            continue
        series.append((name, s["det"], s["fpr"]))
        print(f"[data] {name}: det={s['det']:.4f} fpr={s['fpr']:.4f} n={int(s['n'])} ← {p.name}")
        if baseline_from is None and not np.isnan(s["det_perturbed"]):
            baseline_from = (s["det_perturbed"], s["fpr_perturbed"])
            print(f"[data] No defense (from {p.name}): det={baseline_from[0]:.4f} fpr={baseline_from[1]:.4f}")

    if baseline_from is not None:
        series.insert(0, ("No defense", baseline_from[0], baseline_from[1]))

    if len(series) < 2:
        print("[warn] Fig2: not enough JSONL files; writing empty placeholder")
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.text(0.5, 0.5, "Missing table_bmop_*.jsonl", ha="center")
        fig.savefig(out / "fig2_recovery_fpr.pdf", bbox_inches="tight")
        plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name, det, fpr in series:
        marker, color = STYLE.get(name, ("o", "#333"))
        ms = 180 if "cascade" in name.lower() or "→" in name else 95
        ax.scatter(fpr, det, s=ms, marker=marker, c=color, edgecolors="k",
                   linewidths=0.6, zorder=3, label=name)

    ax.set_xlabel("Benign false-positive rate (↓ better)")
    ax.set_ylabel("Malware detection rate (↑ better)")
    ax.set_xlim(-0.02, max(0.50, max(p[2] for p in series) + 0.05))
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    ax.set_title("BMOP-style evaluation (from JSONL, gate disabled)")
    ax.annotate(
        "ideal", xy=(0.0, 1.0), xytext=(0.10, 0.92),
        fontsize=8, color="#5F6368",
        arrowprops=dict(arrowstyle="->", color="#5F6368", lw=0.8),
    )
    fig.tight_layout()
    fig.savefig(out / "fig2_recovery_fpr.pdf", bbox_inches="tight")
    fig.savefig(out / "fig2_recovery_fpr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out / 'fig2_recovery_fpr.pdf'}")


# ---------------------------------------------------------------------------
# Fig 3 — threshold sweep from sweep_uXXX_cYYY.jsonl
# ---------------------------------------------------------------------------

SWEEP_RE = re.compile(r"sweep_u(\d+)_c(\d+)\.jsonl$", re.I)


def parse_sweep_name(name: str) -> Optional[Tuple[float, float]]:
    m = SWEEP_RE.search(name)
    if not m:
        return None
    u = int(m.group(1)) / 100.0  # 080 -> 0.80
    c = int(m.group(2)) / 100.0  # if 098 -> 0.98; if 90 -> need care
    # filenames like u080_c090 → 0.80, 0.90; u080_c098 → 0.98
    if int(m.group(2)) <= 100:
        c = int(m.group(2)) / 100.0
    return u, c


def fig3_sweep(logs: Path, out: Path) -> None:
    points = []
    for p in sorted(logs.glob("sweep_*.jsonl")):
        uc = parse_sweep_name(p.name)
        if uc is None:
            continue
        s = summarize(p)
        if s is None:
            continue
        u, c = uc
        points.append((u, c, s["det"], s["fpr"], s["acc"], p.name))
        print(f"[data] sweep u={u:.2f} c={c:.2f}: det={s['det']:.4f} fpr={s['fpr']:.4f} acc={s['acc']:.4f}")

    if not points:
        print("[skip] Fig3: no sweep_u*_c*.jsonl found")
        return

    labels = [f"u={u:.2f}\nc={c:.2f}" for u, c, *_ in points]
    dets = [t[2] for t in points]
    fprs = [t[3] for t in points]
    accs = [t[4] for t in points]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(labels)), 3.8))
    ax.bar(x - w, dets, w, label="Det", color="#1A73E8")
    ax.bar(x, accs, w, label="Acc", color="#188038")
    ax.bar(x + w, fprs, w, label="FPR", color="#D93025")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("rs_escalate_vae threshold sweep (from JSONL)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / "fig3_threshold_sweep.pdf", bbox_inches="tight")
    fig.savefig(out / "fig3_threshold_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out / 'fig3_threshold_sweep.pdf'}")


# ---------------------------------------------------------------------------
# Fig 4 — multi-attack grouped bars
# ---------------------------------------------------------------------------

ATTACK_MAP = {
    "static_ga": {
        "RS": ["table_ga_rs.jsonl"],
        "VAE": ["table_ga_vae.jsonl"],
        "Escalate": ["table_ga_esc.jsonl"],
    },
    "static_rl": {
        "RS": ["table_rl_rs.jsonl"],
        "VAE": ["table_rl_vae.jsonl"],
        "Escalate": ["table_rl_esc.jsonl"],
    },
}


def fig4_multi(logs: Path, out: Path) -> None:
    methods = ["RS", "VAE", "Escalate"]
    attack_names = []
    det_mat = []
    fpr_mat = []

    for attack, mmap in ATTACK_MAP.items():
        dets, fprs = [], []
        ok = True
        for m in methods:
            p = find_first(logs, mmap[m])
            if p is None:
                print(f"[skip] Fig4 {attack}/{m}: missing {mmap[m]}")
                ok = False
                break
            s = summarize(p)
            if s is None:
                ok = False
                break
            dets.append(s["det"])
            fprs.append(s["fpr"])
            print(f"[data] {attack}/{m}: det={s['det']:.4f} fpr={s['fpr']:.4f} n={int(s['n'])}")
        if ok:
            attack_names.append(attack)
            det_mat.append(dets)
            fpr_mat.append(fprs)

    if not attack_names:
        print("[skip] Fig4: no GA/RL table_*.jsonl found")
        return

    n_att = len(attack_names)
    fig, axes = plt.subplots(1, n_att, figsize=(4 * n_att, 3.5), sharey=True)
    if n_att == 1:
        axes = [axes]

    x = np.arange(len(methods))
    w = 0.35
    for ax, attack, dets, fprs in zip(axes, attack_names, det_mat, fpr_mat):
        ax.bar(x - w / 2, dets, w, label="Det", color="#1A73E8")
        ax.bar(x + w / 2, fprs, w, label="FPR", color="#D93025")
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylim(0, 1.05)
        ax.set_title(attack)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Rate")
    fig.suptitle("Black-box attacks (from JSONL, gate off)", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "fig4_multi_attack.pdf", bbox_inches="tight")
    fig.savefig(out / "fig4_multi_attack.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out / 'fig4_multi_attack.pdf'}")


# ---------------------------------------------------------------------------
# Optional: print a small markdown summary table
# ---------------------------------------------------------------------------

def print_summary_table(logs: Path) -> None:
    print("\n=== BMOP summary (from JSONL) ===")
    print(f"{'method':<22} {'n':>5} {'det':>7} {'fpr':>7} {'acc':>7}")
    for name, files in BMOP_CANDIDATES.items():
        if name == "No defense":
            continue
        if not files:
            continue
        p = find_first(logs, files)
        if p is None:
            continue
        s = summarize(p)
        if s is None:
            continue
        print(f"{name:<22} {int(s['n']):>5} {s['det']:>7.4f} {s['fpr']:>7.4f} {s['acc']:>7.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build paper figures from inference JSONL")
    ap.add_argument("--logs-dir", type=Path, default=Path("logs"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = ap.parse_args()

    logs = args.logs_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if not logs.is_dir():
        print(f"[error] logs dir not found: {logs.resolve()}")
        print("  Run from purification/ or pass --logs-dir /path/to/logs")
        return

    print(f"[info] logs={logs.resolve()}")
    print(f"[info] out={out.resolve()}")
    print(f"[info] jsonl files: {len(list(logs.glob('*.jsonl')))}")

    fig1_system(out)
    fig2_scatter(logs, out)
    fig3_sweep(logs, out)
    fig4_multi(logs, out)
    print_summary_table(logs)
    print("\nDone. Include figures/*.pdf in LaTeX.")


if __name__ == "__main__":
    main()