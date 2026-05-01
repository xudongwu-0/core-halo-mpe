"""
simple_spread_halo_core.py
==========================
Core-Halo region-partitioned wrapper for MPE simple_spread.

Partition (3 agents / 3 landmarks, directed ring topology):
  Core_i   = {landmark_i}
  Halo_i   = {landmark_(i+1) % N}   (one right-neighbour in ring)

Observation layout per agent (18-dim for N=3, L=3, dim_c=2):
  [vel(2) | pos(2) | lm_0(2) lm_1(2) lm_2(2) | oth_0(2) oth_1(2) | comm_0(2) comm_1(2)]
   0    1   2    3   4    5   6    7   8    9    10   11  12   13   14   15  16   17

Four experiment modes
---------------------
  full        – Exp 0  Full obs,        standard global reward
  core_only   – Exp 1  Obs = core lm,   credit = core only
  halo_core   – Exp 2  Obs = core+halo, credit = core only
  joint_core  – Exp 3  Obs = core+halo, credit = core (×1) + halo (×0.5)

Only get_obs() and rewards() are overridden; the QMIX algorithm and network
architecture are NOT modified.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import chex
import numpy as np
from typing import Dict
from functools import partial

from jaxmarl.environments.mpe.simple_spread import SimpleSpreadMPE
from jaxmarl.environments.mpe.simple import State


# ---------------------------------------------------------------------------
# Region definitions for N agents (landmark i  →  agent i)
# ---------------------------------------------------------------------------
def _build_partition(num_agents: int, num_landmarks: int = None):
    """Core and halo landmark index lists for each agent in a directed ring.

    When num_landmarks == num_agents (default behaviour) each agent owns a
    distinct landmark.  When num_landmarks < num_agents (e.g. L=1 shared
    target search) all agents fall back to landmark indices modulo L, so the
    sole landmark is shared core for every agent and halo collapses onto it.
    """
    L = num_landmarks if num_landmarks is not None else num_agents
    core = {i: [i % L] for i in range(num_agents)}
    halo = {i: [(i + 1) % L] for i in range(num_agents)}
    return core, halo


# Weight given to each halo landmark in joint_core credit assignment
_HALO_WEIGHT = 0.5


# ---------------------------------------------------------------------------
# Environment class
# ---------------------------------------------------------------------------
class SimpleSpreadHaloCoreMPE(SimpleSpreadMPE):
    """
    SimpleSpreadMPE extended with Core-Halo region partitioning.

    Parameters
    ----------
    mode : str
        One of {"full", "core_only", "halo_core", "joint_core"}.
    use_canonical_reward : bool
        If True, always returns the original SimpleSpreadMPE global reward
        regardless of mode.  Used for fair cross-mode evaluation.
    reward_type : str
        "default" = original canonical reward;
        "individual" = per-agent distance to nearest landmark (no collision).
    num_agents / num_landmarks : int
        Must be equal (one landmark per agent) and ≥ 2.
    """

    def __init__(
        self,
        mode: str = "full",
        use_canonical_reward: bool = False,
        reward_type: str = "default",
        num_agents: int = 3,
        num_landmarks: int = 3,
        num_traps: int = 0,
        trap_penalty: float = 5.0,
        trap_sigma: float = 0.15,
        map_scale: float = 1.0,
        **kwargs,
    ):
        assert mode in ("full", "core_only", "halo_core", "joint_core", "halo_sparse"), (
            f"Unknown mode '{mode}'. Choose from full/core_only/halo_core/joint_core/halo_sparse."
        )
        assert reward_type in ("default", "individual"), (
            f"Unknown reward_type '{reward_type}'. Choose from default/individual."
        )
        assert num_agents >= 1 and num_landmarks >= 1, (
            f"num_agents and num_landmarks must be >= 1 "
            f"(got N={num_agents}, L={num_landmarks})."
        )
        assert num_traps >= 0
        assert map_scale > 0, f"map_scale must be positive (got {map_scale})"
        self._num_good = num_landmarks
        self._num_traps = num_traps
        self._trap_penalty = float(trap_penalty)
        self._trap_sigma   = float(trap_sigma)
        self._map_scale    = float(map_scale)
        L_total = num_landmarks + num_traps
        super().__init__(
            num_agents=num_agents,
            num_landmarks=L_total,
            **kwargs,
        )
        self.mode = mode
        self.use_canonical_reward = use_canonical_reward
        self.reward_type = reward_type
        N, L = num_agents, num_landmarks

        self._core_lm, self._halo_lm = _build_partition(N, L)

        # ── Observation index layout ──────────────────────────────────────
        # [vel(2) | pos(2) | good_lm(2*L) trap_lm(2*T) | other(2*(N-1)) | comm(2*(N-1))]
        self._lm_start   = 4
        self._trap_start = self._lm_start  + L * 2
        self._oth_start  = self._lm_start  + L_total * 2
        self._comm_start = self._oth_start + (N - 1) * 2
        obs_total        = self._comm_start + (N - 1) * 2

        # ── Build static per-agent binary observation masks ───────────────
        #    1 = visible, 0 = masked out
        masks = np.zeros((N, obs_total), dtype=np.float32)
        for i in range(N):
            masks[i, 0:4] = 1.0          # vel + pos always visible
            # Trap landmarks are *always* visible to every agent regardless of
            # mode — traps must be perceivable for safe behaviour. They live
            # in obs slots [self._trap_start : self._oth_start].
            if num_traps > 0:
                masks[i, self._trap_start : self._oth_start] = 1.0
            if mode == "full":
                masks[i, :] = 1.0
            elif mode == "core_only":
                for lm in self._core_lm[i]:
                    s = self._lm_start + lm * 2
                    masks[i, s : s + 2] = 1.0
                # no other agents, no comm, no halo landmark
            elif mode in ("halo_core", "joint_core"):
                # core + halo landmarks
                for lm in self._core_lm[i] + self._halo_lm[i]:
                    s = self._lm_start + lm * 2
                    masks[i, s : s + 2] = 1.0
                # neighbouring agents + comm visible as context
                masks[i, self._oth_start :] = 1.0
            elif mode == "halo_sparse":
                # ── Sparse halo: O(1) info per agent regardless of N ─────────
                # vel(2) + pos(2) always set above via masks[i,0:4]=1
                # core landmark
                for lm in self._core_lm[i]:
                    s = self._lm_start + lm * 2
                    masks[i, s : s + 2] = 1.0
                # halo landmark (1 hop right in ring; collapses onto core when L=1)
                for lm in self._halo_lm[i]:
                    s = self._lm_start + lm * 2
                    masks[i, s : s + 2] = 1.0
                # ring-right-neighbour position & comm.  When N=1 there is no
                # other agent at all, so the obs has no "other" slots.
                if N >= 2:
                    right_slot = min(i, N - 2)
                    nb_pos_start  = self._oth_start  + right_slot * 2
                    nb_com_start  = self._comm_start + right_slot * 2
                    masks[i, nb_pos_start  : nb_pos_start  + 2] = 1.0
                    masks[i, nb_com_start  : nb_com_start  + 2] = 1.0
                # Nonzero dims: 4 (vel+pos) + 2 (core lm) + 2 (halo lm)
                #               + 2 (nb pos) + 2 (nb comm) = 12  (constant, O(1) per agent)

        # Store as a JAX constant (static shape, never traced as dynamic)
        self._obs_masks = jnp.array(masks)  # (N, obs_total)

    # ── Reset (override to support map_scale) ────────────────────────────────
    @partial(jax.jit, static_argnums=[0])
    def reset(self, key: chex.PRNGKey):
        """Scale the default [-1, 1] spawn box by self._map_scale on both axes.
        All physics (dt, max_speed, damping, collisions) are unchanged, so a
        larger map takes proportionally more env-steps to traverse."""
        obs, state = super().reset(key)
        state = state.replace(p_pos=state.p_pos * self._map_scale)
        # Rebuild observations with rescaled positions.
        return self.get_obs(state), state

    # ── Observations ─────────────────────────────────────────────────────────
    def get_obs(self, state: State) -> Dict[str, chex.Array]:
        full_obs = super().get_obs(state)
        if self.mode == "full":
            return full_obs
        return {
            agent: full_obs[agent] * self._obs_masks[i]
            for i, agent in enumerate(self.agents)
        }

    # ── Credit assignment (rewards) ───────────────────────────────────────────
    def rewards(self, state: State) -> Dict[str, float]:
        # Default: same canonical global reward as SimpleSpreadMPE, but
        # restricted to the first num_good landmarks (traps don't contribute
        # the "min distance" term) and augmented by a Gaussian trap penalty
        # applied per-agent.
        if self._num_traps == 0:
            return super().rewards(state)

        N, G, T = self.num_agents, self._num_good, self._num_traps
        agent_pos = state.p_pos[:N]                    # (N, 2)
        good_pos  = state.p_pos[N : N + G]             # (G, 2)
        trap_pos  = state.p_pos[N + G : N + G + T]     # (T, 2)

        # Global "good" reward: sum_g -min_a dist(a, good_g)
        d_good = jnp.linalg.norm(
            good_pos[:, None, :] - agent_pos[None, :, :], axis=-1
        )                                              # (G, N)
        global_good = -jnp.sum(jnp.min(d_good, axis=1))

        # Per-agent trap penalty: sum_t exp(-d^2 / 2 sigma^2)
        d_trap = jnp.linalg.norm(
            agent_pos[:, None, :] - trap_pos[None, :, :], axis=-1
        )                                              # (N, T)
        trap_pot = jnp.sum(
            jnp.exp(-0.5 * (d_trap / self._trap_sigma) ** 2), axis=-1
        )                                              # (N,)
        per_agent_trap_pen = -self._trap_penalty * trap_pot   # (N,)

        rew = {
            a: global_good + per_agent_trap_pen[i]
            for i, a in enumerate(self.agents)
        }
        return rew

    # ── Extra diagnostic metrics (called optionally from evaluation) ──────────
    def coverage_metrics(self, state: State, threshold: float = 0.15) -> Dict:
        """
        Compute scalar coverage diagnostics for one state.
        Returns a plain Python dict (not JAX-traced; call this outside jit).
        """
        N, L = self.num_agents, self.num_landmarks

        def _dist(ai, li):
            return float(
                jnp.linalg.norm(state.p_pos[ai] - state.p_pos[N + li])
            )

        # Which landmarks are covered (within threshold) by at least one agent
        covered = [
            any(_dist(ai, li) < threshold for ai in range(N))
            for li in range(L)
        ]
        cover_counts = [
            sum(_dist(ai, li) < threshold for ai in range(N))
            for li in range(L)
        ]
        min_dists = [
            min(_dist(ai, li) for li in range(L))
            for ai in range(N)
        ]
        return {
            "coverage_rate":      sum(covered) / L,
            "duplicate_coverage": sum(max(cnt - 1, 0) for cnt in cover_counts),
            "boundary_coverage":  sum(
                any(_dist(ai, _halo_li) < threshold
                    for _halo_li in self._halo_lm[ai]
                    for ai in range(N))
                for li in range(L)
            ) / L,
            "workload_balance":   float(np.std(min_dists)),
        }
