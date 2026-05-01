# Core-Halo Decomposition: Empirical Validation

This repository contains the code and data to reproduce the two main empirical
figures supporting the Core-Halo decomposition paper.

## Figures

| Figure | File | Description |
|--------|------|-------------|
| Fig. 1 | `figs/fig1_qgap.png` | Q-function gap ‖Q − Q*‖∞ over training for m = 3, 5, 10 |
| Fig. 2 | `figs/fig2_return.png` | Canonical return over training for m = 3, 5, 10 |

Both figures compare three observation modes on a ring gossip topology:
- **Centralized** (`full`): each agent observes all agents and all landmarks
- **Core-Only** (`core_only`): each agent observes only its own core region
- **Halo-Sparse** (`halo_sparse`): each agent observes its core + 1-hop halo (our method)

## Repository Structure

```
vibecoding/
├── README.md                    # this file
├── requirements.txt             # Python dependencies
├── simple_spread_halo_core.py   # Core-Halo MPE environment
├── networked_iql.py             # Networked IQL + ring gossip algorithm
├── run_canon_curve_iql.py       # Multi-GPU training runner
├── plot_results.py              # Produces Fig. 1 and Fig. 2
├── data/                        # Pre-computed training curves
│   ├── N3/ring/{full,halo_sparse,core_only}_seed{0,1,2}/canon_curve.json
│   ├── N5/ring/...
│   └── N10/ring/...
└── figs/                        # Output figures
    ├── fig1_qgap.png
    └── fig2_return.png
```

## Environment Setup

```bash
conda create -n pettingzoo python=3.10
conda activate pettingzoo
pip install -r requirements.txt
# Ensure CUDA 12.4 is on PATH:
export PATH=/usr/local/cuda-12.4/bin:$PATH
```

## Reproducing the Figures

The `data/` directory contains all pre-computed training curves.
To regenerate the figures directly:

```bash
python plot_results.py
# Output: figs/fig1_qgap.png  figs/fig2_return.png
```

To specify a custom data directory or output directory:

```bash
python plot_results.py --data /path/to/data --out /path/to/figs
```

## Reproducing the Training Data

To reproduce the training runs from scratch (requires 8× GPU):

```bash
# m = 3 agents
PATH=/usr/local/cuda-12.4/bin:$PATH conda run -n pettingzoo \
  python run_canon_curve_iql.py \
    --topology ring --mode full,halo_sparse,core_only \
    --num_agents 3 --seeds 3 --total_steps 3000000 \
    --outcome_root data

# m = 5 agents
PATH=/usr/local/cuda-12.4/bin:$PATH conda run -n pettingzoo \
  python run_canon_curve_iql.py \
    --topology ring --mode full,halo_sparse,core_only \
    --num_agents 5 --seeds 3 --total_steps 3000000 \
    --outcome_root data

# m = 10 agents
PATH=/usr/local/cuda-12.4/bin:$PATH conda run -n pettingzoo \
  python run_canon_curve_iql.py \
    --topology ring --mode full,halo_sparse,core_only \
    --num_agents 10 --seeds 3 --total_steps 6000000 \
    --outcome_root data
```

Each command spawns 9 parallel workers (3 modes × 3 seeds), automatically
assigning one worker per GPU. Results are written to
`data/N<m>/ring/<mode>_seed<s>/canon_curve.json`.

After all runs complete, regenerate the figures:

```bash
python plot_results.py
```

## Experimental Details

| Setting | Value |
|---------|-------|
| Algorithm | Networked IQL + ring gossip (Metropolis–Hastings weights) |
| Environment | SimpleSpreadHaloCoreMPE (Core-Halo MPE wrapper) |
| Topology | Ring (each agent communicates with 2 neighbours) |
| Hidden size | 256 (halo_sparse), 128 (full / core_only) |
| Replay buffer | 20 000 (halo_sparse), 5 000 (full / core_only) |
| Discount γ | 0.99 |
| Learning rate | 2.5 × 10⁻⁴ |
| Soft update τ | 0.005 |
| Training steps | 3 M (m = 3, 5) · 6 M (m = 10) |
| Seeds | 3 |
| Q* reference | Mean of last 5 checkpoints of the `full` (centralized) run |
