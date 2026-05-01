#!/usr/bin/env python3
"""
plot_results.py
===============
Reproduce Figures 1 and 2 from the paper.

  Figure 1 — Q-gap convergence  (figA_qgap_all_N.png)
             ||Q(t) - Q*||_inf for Halo-Core vs Hard-Margin, m=3,5,10

  Figure 2 — Canonical return   (figD_return_all_N.png)
             Per-step canonical return for Halo-Core vs Hard-Margin, m=3,5,10

Data layout expected under DATA_ROOT (default: data/):
  data/
    N3/ring/{full,halo_sparse,core_only}_seed{0,1,2}/canon_curve.json
    N5/ring/...
    N10/ring/...

Usage:
    python plot_results.py            # saves PNGs in figs/
    python plot_results.py --data other_dir --out other_out_dir
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

# ── Defaults ──────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
DEFAULT_DATA = _HERE / "data"
DEFAULT_OUT  = _HERE / "figs"

TOPO       = "ring"
SEEDS      = (0, 1, 2)
N_LIST     = (3, 5, 10)
N_LATE_AVG = 5          # last-N checkpoints used for plateau / Q*

# ── Style ─────────────────────────────────────────────────────────────────────
N_COLOR = {3: "#2ca02c", 5: "#9467bd", 10: "#d62728"}
ALPHA   = {"halo_sparse": 0.18, "core_only": 0.18}


# ══════════════════════════════════════════════════════════════════════════════
# Data loaders
# ══════════════════════════════════════════════════════════════════════════════

def _load_runs(root: Path, N: int, mode: str):
    """Load all seeded runs for (N, mode).  Returns list of dicts {steps, q}."""
    runs = []
    for s in SEEDS:
        p = root / f"N{N}" / TOPO / f"{mode}_seed{s}" / "canon_curve.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        cps = d["checkpoints"]
        runs.append({
            "steps": np.array([c["step"] for c in cps]),
            "q":     np.array([c["q_per_agent_action"] for c in cps]),
            "ret":   np.array([c["canon_return"] for c in cps]),
        })
    return runs


def _q_star(root: Path, N: int):
    """Q* = mean of late-training centralized (full) Q-function across seeds."""
    runs = _load_runs(root, N, "full")
    if not runs:
        return None
    late = [r["q"][-N_LATE_AVG:].mean(axis=0) for r in runs]
    return np.mean(np.stack(late), axis=0)   # shape: (agents, actions)


def _smooth(y, w=5):
    """Centered rolling mean with edge padding."""
    if len(y) < w:
        return y
    pad = w // 2
    return np.convolve(np.pad(y, pad, mode="edge"), np.ones(w) / w, mode="valid")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Q-gap convergence
# ══════════════════════════════════════════════════════════════════════════════

def fig_qgap(root: Path, out_dir: Path):
    """
    One panel: ||Q(t) - Q*||_inf for Halo-Core (solid) and Hard-Margin (dashed),
    m = 3, 5, 10.  Colour encodes m.  Q* is the late-plateau of Centralized.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for N in N_LIST:
        color  = N_COLOR[N]
        q_star = _q_star(root, N)
        if q_star is None:
            print(f"  [fig1] no `full` data for N={N} — skipped")
            continue
        for mode in ("halo_sparse", "core_only"):
            runs = _load_runs(root, N, mode)
            if not runs:
                continue
            gaps = np.stack([
                np.max(np.abs(r["q"] - q_star[None]), axis=(1, 2)) for r in runs
            ])
            steps = runs[0]["steps"]
            mu, sd = gaps.mean(0), gaps.std(0)
            ls     = "-" if mode == "halo_sparse" else "--"
            label  = f"m={N} {'Halo-Core' if mode == 'halo_sparse' else 'Hard-Margin'}"
            ax.plot(steps, mu, color=color, ls=ls, lw=2.0, label=label)
            ax.fill_between(steps,
                            np.maximum(mu - sd, 1e-4),
                            mu + sd, color=color, alpha=ALPHA[mode])

    ax.set_yscale("log")
    ax.set_xlabel("Total environment steps")
    ax.set_ylabel(r"$\|Q(t) - Q^\star\|_\infty$")
    ax.set_title(
        "Q-gap convergence — m=3, 5, 10 | Colour: m  |  Solid: Halo-Core  |  Dashed: Hard-Margin\n"
        r"$Q^\star$ = late-training Centralized plateau (per $m$)"
    )
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
    ax.grid(alpha=0.3, which="both")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=8.5, ncol=2, loc="lower left", framealpha=0.9)

    out = out_dir / "fig1_qgap.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Canonical return
# ══════════════════════════════════════════════════════════════════════════════

def fig_return(root: Path, out_dir: Path):
    """
    One panel: canonical return for Halo-Core (solid) and Hard-Margin (dashed),
    m = 3, 5, 10.  Colour encodes m.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for N in N_LIST:
        color = N_COLOR[N]
        for mode in ("halo_sparse", "core_only"):
            runs = _load_runs(root, N, mode)
            if not runs:
                continue
            arr   = np.stack([r["ret"] for r in runs])
            steps = runs[0]["steps"]
            mu, sd = arr.mean(0), arr.std(0)
            ls    = "-" if mode == "halo_sparse" else "--"
            label = f"m={N} {'Halo-Core' if mode == 'halo_sparse' else 'Hard-Margin'}"
            ax.plot(steps, mu, color=color, ls=ls, lw=2.0, label=label)
            ax.fill_between(steps, mu - sd, mu + sd, color=color, alpha=ALPHA[mode])

    ax.set_xlabel("Total environment steps")
    ax.set_ylabel("Canonical return")
    ax.set_title(
        "Canonical return — m=3, 5, 10 | Colour: m  |  Solid: Halo-Core  |  Dashed: Hard-Margin"
    )
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=8.5, ncol=2, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    out = out_dir / "fig2_return.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Reproduce paper figures 1 and 2")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA),
                        help="Root directory containing N3/, N5/, N10/ sub-dirs "
                             "(default: %(default)s)")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT),
                        help="Output directory for PNG files (default: %(default)s)")
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir  = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data root : {data_dir}")
    print(f"Output dir: {out_dir}")
    print()

    print("=== Figure 1: Q-gap convergence ===")
    fig_qgap(data_dir, out_dir)

    print("=== Figure 2: Canonical return ===")
    fig_return(data_dir, out_dir)


if __name__ == "__main__":
    main()
