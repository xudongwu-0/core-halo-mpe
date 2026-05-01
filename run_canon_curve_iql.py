#!/usr/bin/env python3
"""
run_canon_curve_iql.py
======================
Train Networked IQL with canonical-return checkpointing.
Spawns one worker per (topology, mode, seed) triple, each pinned to a GPU.

Master mode (runs all combinations and waits):
  python run_canon_curve_iql.py \\
      --topology ring --mode full,halo_sparse,core_only \\
      --num_agents 3 --seeds 3 --total_steps 3000000 \\
      --outcome_root data

Worker mode (single experiment, called internally by master):
  CUDA_VISIBLE_DEVICES=0 python run_canon_curve_iql.py \\
      --worker --topology ring --mode halo_sparse --seed 0 \\
      --num_agents 3 --total_steps 3000000 --outcome_root data

Output layout:
  <outcome_root>/N<m>/<topology>/<mode>_seed<s>/canon_curve.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "baselines", "QLearning"))

# ── Flax 0.8.5 / JAX 0.4.38 compatibility patch ──────────────────────────────
import flax.core.tracers as _flax_tracers

def _patched_trace_level(main):
    if not main:
        return float("-inf")
    try:
        return main.level
    except AttributeError:
        return 0

_flax_tracers.trace_level = _patched_trace_level
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np

OUTCOME_ROOT = os.path.join(_HERE, "data")
MODES = ["full", "core_only", "halo_core", "halo_sparse"]
TOPOLOGIES = ["identity", "ring", "complete", "star"]
LABELS = {
    "full":         "Centralized (Full obs)",
    "core_only":    "Hard-Margin (Core-only)",
    "halo_core":    "Halo-Core (dense)",
    "joint_core":   "Joint-Core",
    "halo_sparse":  "Halo-Sparse (O(1) comm)",
}
TOPO_LABELS = {
    "identity": "No gossip (W=I)",
    "ring":     "Ring gossip",
    "complete": "Complete gossip",
    "star":     "Star gossip",
}
COLORS = {
    "full":         "#1f77b4",
    "core_only":    "#d62728",
    "halo_core":    "#2ca02c",
    "joint_core":   "#ff7f0e",
    "halo_sparse":  "#9467bd",
}
TOPO_LINESTYLES = {
    "identity": "-",
    "ring":     "--",
    "complete": "-.",
    "star":     ":",
}


def _outcome_dir(topology: str, num_agents: int = 3,
                 outcome_root: str | None = None) -> str:
    root = outcome_root if outcome_root is not None else OUTCOME_ROOT
    return os.path.join(root, f"N{num_agents}", topology)


# ═══════════════════════════════════════════════════════════════════════════════
# Worker: one (topology, mode, seed) experiment
# ═══════════════════════════════════════════════════════════════════════════════

def run_worker(topology: str, mode: str, seed: int, total_steps: int,
               canon_interval: int, num_agents: int = 3,
               num_landmarks: int | None = None,
               num_traps: int = 0,
               map_scale: float = 1.0,
               outcome_root: str | None = None) -> None:
    if num_landmarks is None:
        num_landmarks = num_agents
    import jax
    import jax.numpy as jnp

    from jaxmarl.wrappers.baselines import MPELogWrapper, CTRolloutManager
    from networked_iql import make_train, ScannedRNN, RNNQNetwork
    from simple_spread_halo_core import SimpleSpreadHaloCoreMPE

    print(f"\n{'='*60}")
    print(f"  Worker: topology={topology}  mode={mode}  seed={seed}")
    print(f"  num_agents={num_agents}  num_landmarks={num_landmarks}  num_traps={num_traps}  map_scale={map_scale}")
    print(f"  JAX backend: {jax.default_backend()}")
    print(f"  total_steps={total_steps:,}  canon_interval={canon_interval:,}")
    print(f"{'='*60}\n")
    sys.stdout.flush()

    # ── Config (per-mode hyperparams: richer obs needs bigger buffer/network) ──
    # core_only:    ~6 nonzero features            → small net, small buffer
    # halo_sparse:  ~12 nonzero features (const)   → small net, moderate buffer
    # halo_core:    ~24 nonzero features            → bigger buffer for diverse exp
    # full:         obs_dim scales as 6N            → scale net & buffer with N
    MODE_OVERRIDES = {
        "core_only":   dict(HIDDEN_SIZE=128, BUFFER_SIZE=5_000,  BUFFER_BATCH_SIZE=32),
        "halo_sparse": dict(HIDDEN_SIZE=128, BUFFER_SIZE=8_000,  BUFFER_BATCH_SIZE=32),
        "halo_core":   dict(HIDDEN_SIZE=256, BUFFER_SIZE=20_000, BUFFER_BATCH_SIZE=64),
        "full":        dict(HIDDEN_SIZE=128, BUFFER_SIZE=5_000,  BUFFER_BATCH_SIZE=32),
    }
    # Scale full-obs network for large N (obs_dim = 6N grows)
    if mode == "full" and num_agents >= 10:
        MODE_OVERRIDES["full"] = dict(HIDDEN_SIZE=512, BUFFER_SIZE=20_000, BUFFER_BATCH_SIZE=64)
    elif mode == "full" and num_agents >= 5:
        MODE_OVERRIDES["full"] = dict(HIDDEN_SIZE=256, BUFFER_SIZE=10_000, BUFFER_BATCH_SIZE=64)
    overrides = MODE_OVERRIDES.get(mode, {})
    cfg = {
        "ALG_NAME": "networked_iql",
        "NUM_ENVS": 8, "NUM_STEPS": 26, "NUM_EPOCHS": 1, "NUM_SEEDS": 1,
        "HIDDEN_SIZE": overrides.get("HIDDEN_SIZE", 128),
        "BUFFER_SIZE": overrides.get("BUFFER_SIZE", 5_000),
        "BUFFER_BATCH_SIZE": overrides.get("BUFFER_BATCH_SIZE", 32),
        "LEARNING_STARTS": 1_000,
        "LR": 0.003, "LR_LINEAR_DECAY": False, "MAX_GRAD_NORM": 25,
        "GAMMA": 0.9,
        "EPS_START": 1.0, "EPS_FINISH": 0.05, "EPS_DECAY": 0.5,
        "TARGET_UPDATE_INTERVAL": 200, "TAU": 1.0,
        "TEST_DURING_TRAINING": True, "TEST_INTERVAL": 0.05,
        "TEST_NUM_STEPS": 30, "TEST_NUM_ENVS": 512,
        "LOG_AGENTS_SEPARATELY": True,
        "WANDB_MODE": "disabled", "ENTITY": "", "PROJECT": "iql_canon",
        "WANDB_LOG_ALL_SEEDS": False, "SAVE_PATH": None,
        "ENV_NAME": "MPE_simple_spread_v3", "ENV_KWARGS": {}, "HYP_TUNE": False,
        "SEED": seed,
        "GOSSIP_TOPOLOGY": topology,
    }
    print(f"  mode={mode}  HIDDEN={cfg['HIDDEN_SIZE']}  "
          f"BUFFER={cfg['BUFFER_SIZE']}  BATCH={cfg['BUFFER_BATCH_SIZE']}")
    sys.stdout.flush()

    # Chunked training
    steps_per_update   = cfg["NUM_STEPS"] * cfg["NUM_ENVS"]
    full_num_updates   = total_steps // steps_per_update
    chunk_updates      = max(1, canon_interval // steps_per_update)
    chunk_actual_steps = chunk_updates * steps_per_update
    total_chunks       = max(1, total_steps // chunk_actual_steps)

    print(f"  NUM_ENVS={cfg['NUM_ENVS']}  steps_per_update={steps_per_update}")
    print(f"  full_num_updates={full_num_updates}  chunk_updates={chunk_updates}")
    print(f"  chunk_actual_steps={chunk_actual_steps:,}  total_chunks={total_chunks}")
    sys.stdout.flush()

    cfg["TOTAL_TIMESTEPS"] = chunk_actual_steps
    cfg["EPS_NUM_UPDATES"] = full_num_updates

    # ── Environment ───────────────────────────────────────────────────────────
    env_train = SimpleSpreadHaloCoreMPE(mode=mode, num_agents=num_agents,
                                        num_landmarks=num_landmarks,
                                        num_traps=num_traps,
                                        map_scale=map_scale)
    env_train = MPELogWrapper(env_train)

    # ── Canonical-reward evaluation ──────────────────────────────────────────
    COVER_THRESHOLD = 0.1   # landmark "covered" if agent within this radius

    def _eval_canonical(train_state_obj, n_envs=512, n_steps=25):
        eval_env = SimpleSpreadHaloCoreMPE(
            mode=mode, use_canonical_reward=True,
            num_agents=num_agents, num_landmarks=num_landmarks,
            num_traps=num_traps,
            map_scale=map_scale,
        )
        eval_cm = CTRolloutManager(eval_env, batch_size=n_envs)
        network = RNNQNetwork(
            action_dim=eval_cm.max_action_space,
            hidden_dim=cfg["HIDDEN_SIZE"],
        )
        params = train_state_obj.params

        def _batchify(x):
            return jnp.stack([x[a] for a in eval_env.agents])

        def _step(carry, _):
            hs, obs, dones, env_state, rng = carry
            rng, rng_s = jax.random.split(rng)
            _obs   = _batchify(obs)[:, jnp.newaxis]
            _dones = _batchify(dones)[:, jnp.newaxis]
            new_hs, q_vals = jax.vmap(network.apply, in_axes=(0, 0, 0, 0))(
                params, hs, _obs, _dones,
            )
            q_vals = q_vals.squeeze(1)   # (N_agents, n_envs, n_actions)
            avail   = eval_cm.get_valid_actions(env_state)
            q_masked = q_vals - (1 - _batchify(avail)) * 1e10
            actions = jnp.argmax(q_masked, axis=-1)
            actions = {a: actions[i] for i, a in enumerate(eval_env.agents)}
            obs, env_state, rewards, dones, _ = eval_cm.batch_step(rng_s, env_state, actions)
            # Per-step metrics
            mean_q = q_vals.mean()   # scalar: mean Q over agents/envs/actions
            # env_state.p_pos: (n_envs, N+L_total, 2)  where L_total = num_landmarks+num_traps
            p_pos = env_state.p_pos   # (n_envs, N+L_total, 2)
            agent_pos = p_pos[:, :num_agents, :]                              # (n_envs, N, 2)
            lm_pos    = p_pos[:, num_agents : num_agents + num_landmarks, :]  # (n_envs, L_good, 2) — traps excluded
            # dist[e, i, j] = dist(agent_i, landmark_j) for env e
            dist = jnp.linalg.norm(
                agent_pos[:, :, jnp.newaxis, :] - lm_pos[:, jnp.newaxis, :, :],
                axis=-1,
            )   # (n_envs, N, L)
            covered_by_any = jnp.any(dist < COVER_THRESHOLD, axis=1)  # (n_envs, L)
            coverage_rate = covered_by_any.mean()                       # scalar
            success_rate  = jnp.all(covered_by_any, axis=-1).mean()    # scalar
            # Per (agent, action) Q vector — averaged over evaluation envs.
            # Used downstream to compute Q–Q* L_inf gap curves.
            q_per_agent_action = q_vals.mean(axis=1)  # (N_agents, n_actions)
            return (new_hs, obs, dones, env_state, rng), (rewards["__all__"], mean_q, coverage_rate, success_rate, q_per_agent_action)

        rng = jax.random.PRNGKey(42)
        init_obs, env_state = eval_cm.batch_reset(rng)
        init_dones = {a: jnp.zeros(n_envs, dtype=bool)
                      for a in eval_env.agents + ["__all__"]}
        hs = ScannedRNN.initialize_carry(
            cfg["HIDDEN_SIZE"], len(eval_env.agents), n_envs,
        )
        _, (rew_seq, q_seq, cov_seq, suc_seq, q_aa_seq) = jax.jit(
            lambda: jax.lax.scan(
                _step,
                (hs, init_obs, init_dones, env_state, rng),
                None, n_steps,
            )
        )()
        episode_returns = jnp.sum(rew_seq, axis=0)
        # Average Q[agent, action] over the rollout's time axis (and envs handled inside _step).
        q_aa_mean = jnp.mean(q_aa_seq, axis=0)        # (N_agents, n_actions)
        return {
            "canon_return":  float(jnp.mean(episode_returns)),
            "mean_Q":        float(jnp.mean(q_seq)),
            "coverage_rate": float(jnp.mean(cov_seq)),
            "success_rate":  float(jnp.mean(suc_seq)),
            "q_per_agent_action": np.asarray(q_aa_mean).tolist(),
        }

    # ── Build train_fn ────────────────────────────────────────────────────────
    train_fn  = make_train(cfg, env_train)
    train_jit = jax.jit(train_fn)

    rng           = jax.random.PRNGKey(seed)
    runner_state  = None
    checkpoints   = []
    out_dir       = os.path.join(_outcome_dir(topology, num_agents, outcome_root), f"{mode}_seed{seed}")
    os.makedirs(out_dir, exist_ok=True)

    for chunk_idx in range(total_chunks):
        current_step = (chunk_idx + 1) * chunk_actual_steps

        t0 = time.time()
        if runner_state is None:
            outs = jax.block_until_ready(train_jit(rng))
        else:
            outs = jax.block_until_ready(train_jit(rng, runner_state))
        elapsed = time.time() - t0

        runner_state     = outs["runner_state"]
        train_state_obj  = runner_state[0]

        eval_res = _eval_canonical(train_state_obj, n_envs=512, n_steps=25)
        canon = eval_res["canon_return"]

        checkpoints.append({
            "step":          current_step,
            "canon_return":  round(eval_res["canon_return"],  4),
            "mean_Q":        round(eval_res["mean_Q"],        4),
            "coverage_rate": round(eval_res["coverage_rate"], 4),
            "success_rate":  round(eval_res["success_rate"],  4),
            "q_per_agent_action": eval_res["q_per_agent_action"],
            "chunk_idx":     chunk_idx,
        })

        pct = 100.0 * current_step / total_steps
        print(
            f"  [{topology}/{mode}@seed{seed}]  chunk {chunk_idx+1:3d}/{total_chunks}"
            f"  step={current_step:>8,}  ({pct:5.1f}%)"
            f"  canon={canon:+8.2f}  cov={eval_res['coverage_rate']:.3f}"
            f"  suc={eval_res['success_rate']:.3f}  train_time={elapsed:.1f}s"
        )
        sys.stdout.flush()

        # Save incrementally
        curve_path = os.path.join(out_dir, "canon_curve.json")
        with open(curve_path, "w") as f:
            json.dump(
                {"topology": topology, "mode": mode, "seed": seed,
                 "num_agents": num_agents,
                 "num_landmarks": num_landmarks,
                 "num_traps": num_traps,
                 "map_scale": map_scale,
                 "total_steps": total_steps,
                 "canon_interval": canon_interval,
                 "checkpoints": checkpoints},
                f, indent=2,
            )

    print(f"\n  ✓ Done: {curve_path}")
    sys.stdout.flush()


# ═══════════════════════════════════════════════════════════════════════════════
# Master: launch workers across GPUs
# ═══════════════════════════════════════════════════════════════════════════════

def run_master(
    topologies: list[str],
    modes: list[str],
    seeds: list[int],
    total_steps: int,
    canon_interval: int,
    gpus: list[int] | None,
    num_agents: int = 3,
    num_landmarks: int | None = None,
    num_traps: int = 0,
    map_scale: float = 1.0,
    outcome_root: str | None = None,
) -> None:
    jobs = [(t, m, s) for t in topologies for m in modes for s in seeds]
    if gpus is None:
        import subprocess as _sp
        r = _sp.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        gpus = [int(x) for x in r.stdout.strip().splitlines()]
    gpu_pool = list(gpus)

    print(f"\nLaunching {len(jobs)} workers on {len(gpu_pool)} GPUs")
    print(f"  topologies={topologies}  modes={modes}  seeds={seeds}")
    print(f"  total_steps={total_steps:,}  canon_interval={canon_interval:,}\n")

    procs = []
    for idx, (topo, mode, seed) in enumerate(jobs):
        gpu = gpu_pool[idx % len(gpu_pool)]
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env_vars.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        env_vars["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"

        cmd = [
            sys.executable, __file__,
            "--worker",
            "--topology", topo,
            "--mode", mode,
            "--seed", str(seed),
            "--total_steps", str(total_steps),
            "--canon_interval", str(canon_interval),
            "--num_agents", str(num_agents),
        ]
        if num_landmarks is not None:
            cmd += ["--num_landmarks", str(num_landmarks)]
        if num_traps:
            cmd += ["--num_traps", str(num_traps)]
        if map_scale != 1.0:
            cmd += ["--map_scale", str(map_scale)]
        if outcome_root is not None:
            cmd += ["--outcome_root", outcome_root]

        log_dir = os.path.join(_outcome_dir(topo, num_agents, outcome_root), f"{mode}_seed{seed}")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "canon_curve_log.txt")
        log_fh = open(log_path, "w")

        print(f"  GPU {gpu}: {topo}/{mode}/seed{seed}  → {log_path}")
        p = subprocess.Popen(cmd, env=env_vars, stdout=log_fh, stderr=subprocess.STDOUT)
        procs.append((topo, mode, seed, p, log_fh))

    print(f"\n  Waiting for {len(procs)} workers …\n")
    for topo, mode, seed, p, fh in procs:
        p.wait()
        fh.close()
        status = "✓" if p.returncode == 0 else f"✗ (rc={p.returncode})"
        print(f"  {status}  {topo}/{mode}/seed{seed}")

    print("\n  All workers finished.")
    print("  Run `python plot_results.py --data <outcome_root>` to regenerate figures.")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Networked IQL Canon-Curve Experiments"
    )
    parser.add_argument("--worker", action="store_true",
                        help="Run as a single-experiment worker")
    parser.add_argument("--topology", type=str, default="all",
                        choices=TOPOLOGIES + ["all"],
                        help="Gossip topology (default: all)")
    parser.add_argument("--mode", type=str, default="all",
                        help="Mode(s): 'all', 'collab', or comma-separated (full,halo_sparse,core_only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of seeds for master mode")
    parser.add_argument("--total_steps", type=int, default=10_000_000)
    parser.add_argument("--canon_interval", type=int, default=200_000)
    parser.add_argument("--num_agents", type=int, default=3)
    parser.add_argument("--num_landmarks", type=int, default=None,
                        help="Number of GOOD landmarks (default: same as num_agents). "
                             "Use --num_landmarks 1 for shared-target search.")
    parser.add_argument("--num_traps", type=int, default=0,
                        help="Number of trap landmarks (negative reward zones).")
    parser.add_argument("--map_scale", type=float, default=1.0,
                        help="Multiplicative scale of the spawn box (default 1.0 = 2x2 MPE unit square). "
                             "Physics/speed unchanged, so larger scale = longer horizon.")
    parser.add_argument("--outcome_root", type=str, default=None,
                        help="Output root directory (default: data/)")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU indices (auto-detect if omitted)")

    args = parser.parse_args()

    if args.worker:
        run_worker(
            topology=args.topology,
            mode=args.mode,
            seed=args.seed,
            total_steps=args.total_steps,
            canon_interval=args.canon_interval,
            num_agents=args.num_agents,
            num_landmarks=args.num_landmarks,
            num_traps=args.num_traps,
            map_scale=args.map_scale,
            outcome_root=args.outcome_root,
        )
    else:
        topos = TOPOLOGIES if args.topology == "all" else [args.topology]
        if args.mode == "all":
            mds = MODES
        elif args.mode == "collab":
            mds = ["full", "halo_sparse", "core_only"]
        else:
            mds = [m.strip() for m in args.mode.split(",")]
        seeds = list(range(args.seeds))
        gpus = [int(x) for x in args.gpus.split(",")] if args.gpus else None
        run_master(
            topologies=topos,
            modes=mds,
            seeds=seeds,
            total_steps=args.total_steps,
            canon_interval=args.canon_interval,
            gpus=gpus,
            num_agents=args.num_agents,
            num_landmarks=args.num_landmarks,
            num_traps=args.num_traps,
            map_scale=args.map_scale,
            outcome_root=args.outcome_root,
        )
