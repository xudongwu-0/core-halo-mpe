"""
networked_iql.py
================
Networked Independent Q-Learning (IQL) with Gossip Communication.

Maps to Algorithm 1 (DLSA) from the paper:
  - Each agent i maintains independent Q-network parameters θ_i
  - Local update: TD gradient step on θ_i using agent i's own observations
  - Gossip step: θ_i ← Σ_j W[i,j] θ_j  (doubly stochastic W)

Supported gossip topologies:
  identity  - W = I  (no gossip, pure IQL baseline)
  ring      - Metropolis-Hastings weights on undirected ring
  complete  - W = 11^T/N  (full averaging)
  star      - Node 0 hub, connected to all others

Usage (from vibecoding/):
  # Direct training
  python networked_iql.py --topology ring --mode full

  # As a library
  from networked_iql import make_train, make_gossip_matrix
"""

import os
import copy
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from typing import Any

import chex
import optax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import flashbax as fbx
import wandb

from omegaconf import OmegaConf

from jaxmarl import make
from jaxmarl.environments.smax import map_name_to_scenario
from jaxmarl.environments.overcooked import overcooked_layouts
from jaxmarl.wrappers.baselines import (
    SMAXLogWrapper,
    MPELogWrapper,
    LogWrapper,
    CTRolloutManager,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Network Architecture (same as QMIX — one RNN Q-network per agent)
# ═══════════════════════════════════════════════════════════════════════════════


class ScannedRNN(nn.Module):

    @partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        rnn_state = carry
        ins, resets = x
        hidden_size = ins.shape[-1]
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(hidden_size, *ins.shape[:-1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(hidden_size)(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(hidden_size, *batch_size):
        return nn.GRUCell(hidden_size, parent=None).initialize_carry(
            jax.random.PRNGKey(0), (*batch_size, hidden_size)
        )


class RNNQNetwork(nn.Module):
    action_dim: int
    hidden_dim: int
    init_scale: float = 1.0

    @nn.compact
    def __call__(self, hidden, obs, dones):
        embedding = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(self.init_scale),
            bias_init=constant(0.0),
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        q_vals = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(self.init_scale),
            bias_init=constant(0.0),
        )(embedding)

        return hidden, q_vals


# ═══════════════════════════════════════════════════════════════════════════════
# Gossip Communication
# ═══════════════════════════════════════════════════════════════════════════════


def _metropolis_hastings(adj: np.ndarray) -> jnp.ndarray:
    """Convert adjacency matrix to Metropolis-Hastings doubly-stochastic W."""
    N = adj.shape[0]
    W = np.zeros((N, N))
    degrees = adj.sum(axis=1)
    for i in range(N):
        for j in range(N):
            if i != j and adj[i, j]:
                W[i, j] = 1.0 / (1.0 + max(degrees[i], degrees[j]))
        W[i, i] = 1.0 - W[i].sum()
    return jnp.array(W, dtype=jnp.float32)


def make_gossip_matrix(topology: str, num_agents: int) -> jnp.ndarray:
    """
    Build a doubly-stochastic gossip matrix W ∈ R^{N×N}.

    Parameters
    ----------
    topology : str
        One of {"identity", "ring", "complete", "star"}.
    num_agents : int
        Number of agents N.

    Returns
    -------
    W : jnp.ndarray, shape (N, N), doubly stochastic
    """
    N = num_agents
    if topology == "identity":
        return jnp.eye(N, dtype=jnp.float32)
    elif topology == "complete":
        return jnp.ones((N, N), dtype=jnp.float32) / N
    elif topology == "ring":
        adj = np.zeros((N, N))
        for i in range(N):
            adj[i, (i + 1) % N] = 1
            adj[i, (i - 1) % N] = 1
        return _metropolis_hastings(adj)
    elif topology == "star":
        adj = np.zeros((N, N))
        for i in range(1, N):
            adj[0, i] = 1
            adj[i, 0] = 1
        return _metropolis_hastings(adj)
    else:
        raise ValueError(
            f"Unknown gossip topology: {topology}. "
            f"Choose from: identity, ring, complete, star"
        )


def gossip_step(params, W):
    """θ_i ← Σ_j W[i,j] θ_j  for all agents simultaneously."""
    return jax.tree.map(
        lambda p: jnp.einsum('ij,j...->i...', W, p),
        params,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════════════════════


@chex.dataclass(frozen=True)
class Timestep:
    obs: dict
    actions: dict
    rewards: dict
    dones: dict
    avail_actions: dict


class CustomTrainState(TrainState):
    target_network_params: Any
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


# ═══════════════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════════════


def make_train(config, env):
    """
    Build the Networked IQL training function.

    Key config entries
    ------------------
    GOSSIP_TOPOLOGY : str
        "identity" (no gossip), "ring", "complete", or "star".
    EPS_NUM_UPDATES : int, optional
        Total number of updates for epsilon/LR schedule (for chunked training).
    """

    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )

    # EPS_NUM_UPDATES: for chunked training, this should span the full run
    eps_num_updates = config.get("EPS_NUM_UPDATES", config["NUM_UPDATES"])

    wrapped_env = CTRolloutManager(env, batch_size=config["NUM_ENVS"])
    test_env = CTRolloutManager(env, batch_size=config["TEST_NUM_ENVS"])

    # ── Epsilon-greedy exploration ────────────────────────────────────────────

    def eps_scheduler(t):
        return jnp.clip(
            (
                (config["EPS_FINISH"] - config["EPS_START"])
                * t
                / (config["EPS_DECAY"] * eps_num_updates)
            )
            + config["EPS_START"],
            config["EPS_FINISH"],
        )

    def get_greedy_actions(q_vals, valid_actions):
        unavail_actions = 1 - valid_actions
        q_vals = q_vals - (unavail_actions * 1e10)
        return jnp.argmax(q_vals, axis=-1)

    def eps_greedy_exploration(rng, q_vals, eps, valid_actions):
        rng_a, rng_e = jax.random.split(rng)
        greedy_actions = get_greedy_actions(q_vals, valid_actions)
        chosed_actions = jnp.where(
            jax.random.uniform(rng_e, greedy_actions.shape) < eps,
            jax.random.choice(
                rng_a,
                jnp.arange(q_vals.shape[-1]),
                shape=greedy_actions.shape,
            ),
            greedy_actions,
        )
        return chosed_actions

    # ── Network & gossip ─────────────────────────────────────────────────────

    network = RNNQNetwork(
        action_dim=wrapped_env.max_action_space,
        hidden_dim=config["HIDDEN_SIZE"],
    )

    gossip_topology = config.get("GOSSIP_TOPOLOGY", "identity")
    gossip_matrix = make_gossip_matrix(gossip_topology, env.num_agents)

    def batchify(x):
        return jnp.stack([x[agent] for agent in env.agents])

    def unbatchify(x):
        return {agent: x[i] for i, agent in enumerate(env.agents)}

    # ── Replay buffer (trajectory buffer, same as QMIX) ─────────────────────

    buffer = fbx.make_trajectory_buffer(
        max_length_time_axis=config["BUFFER_SIZE"] // config["NUM_ENVS"],
        min_length_time_axis=config["BUFFER_BATCH_SIZE"],
        sample_batch_size=config["BUFFER_BATCH_SIZE"],
        add_batch_size=config["NUM_ENVS"],
        sample_sequence_length=1,
        period=1,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # train() closure
    # ══════════════════════════════════════════════════════════════════════════

    def train(rng, initial_runner_state=None):
        original_seed = rng[1]

        # ── Init environment ─────────────────────────────────────────────────
        rng, _rng = jax.random.split(rng)
        init_obs, env_state = wrapped_env.batch_reset(_rng)
        init_dones = {
            agent: jnp.zeros((config["NUM_ENVS"]), dtype=bool)
            for agent in env.agents + ["__all__"]
        }

        # ── Init replay buffer (sample a trajectory to determine structure) ──
        def _env_sample_step(env_state, unused):
            rng, key_a, key_s = jax.random.split(
                jax.random.PRNGKey(0), 3
            )
            key_a = jax.random.split(key_a, env.num_agents)
            actions = {
                agent: wrapped_env.batch_sample(key_a[i], agent)
                for i, agent in enumerate(env.agents)
            }
            avail_actions = wrapped_env.get_valid_actions(env_state.env_state)
            obs, env_state, rewards, dones, infos = wrapped_env.batch_step(
                key_s, env_state, actions
            )
            timestep = Timestep(
                obs=obs,
                actions=actions,
                rewards=rewards,
                dones=dones,
                avail_actions=avail_actions,
            )
            return env_state, timestep

        _, sample_traj = jax.lax.scan(
            _env_sample_step, env_state, None, config["NUM_STEPS"]
        )
        sample_traj_unbatched = jax.tree.map(
            lambda x: x[:, 0], sample_traj
        )  # remove the NUM_ENV dim
        buffer_state = buffer.init(sample_traj_unbatched)

        # ── Init N independent Q-networks ────────────────────────────────────
        rng, _rng = jax.random.split(rng)

        init_x = (
            jnp.zeros((1, 1, wrapped_env.obs_size)),
            jnp.zeros((1, 1)),
        )
        init_hs = ScannedRNN.initialize_carry(config["HIDDEN_SIZE"], 1)

        # Each agent gets different random init
        agent_rngs = jax.random.split(_rng, env.num_agents)
        all_params = jax.vmap(
            lambda r: network.init(r, init_hs, *init_x)
        )(agent_rngs)
        # all_params: pytree where each leaf has shape (num_agents, ...)

        # ── Optimizer ────────────────────────────────────────────────────────
        def linear_schedule(count):
            frac = 1.0 - (count / (eps_num_updates * config["NUM_EPOCHS"]))
            return config["LR"] * jnp.maximum(frac, 0.0)

        lr = linear_schedule if config.get("LR_LINEAR_DECAY", False) else config["LR"]
        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=lr, eps=1e-5),
        )

        train_state = CustomTrainState.create(
            apply_fn=network.apply,
            params=all_params,
            target_network_params=jax.tree.map(jnp.copy, all_params),
            tx=tx,
        )

        # ══════════════════════════════════════════════════════════════════════
        # _update_step: one training iteration
        # ══════════════════════════════════════════════════════════════════════

        def _update_step(runner_state, unused):

            train_state, buffer_state, test_state, rng = runner_state

            # ── SAMPLE PHASE ─────────────────────────────────────────────────
            def _step_env(carry, _):
                hs, last_obs, last_dones, env_state, rng = carry
                rng, rng_a, rng_s = jax.random.split(rng, 3)

                # (num_agents, 1 (dummy time), num_envs, obs_size)
                _obs = batchify(last_obs)[:, np.newaxis]
                _dones = batchify(last_dones)[:, np.newaxis]

                # Per-agent forward: each agent uses its OWN params
                new_hs, q_vals = jax.vmap(
                    network.apply, in_axes=(0, 0, 0, 0)
                )(
                    train_state.params, hs, _obs, _dones,
                )
                q_vals = q_vals.squeeze(axis=1)
                # (num_agents, num_envs, num_actions)

                # Explore
                avail_actions = wrapped_env.get_valid_actions(env_state.env_state)

                eps = eps_scheduler(train_state.n_updates)
                _rngs = jax.random.split(rng_a, env.num_agents)
                actions = jax.vmap(
                    eps_greedy_exploration, in_axes=(0, 0, None, 0)
                )(_rngs, q_vals, eps, batchify(avail_actions))
                actions = unbatchify(actions)

                new_obs, new_env_state, rewards, dones, infos = (
                    wrapped_env.batch_step(rng_s, env_state, actions)
                )
                timestep = Timestep(
                    obs=last_obs,
                    actions=actions,
                    rewards=jax.tree.map(
                        lambda x: config.get("REW_SCALE", 1) * x, rewards
                    ),
                    dones=last_dones,
                    avail_actions=avail_actions,
                )
                return (new_hs, new_obs, dones, new_env_state, rng), (
                    timestep,
                    infos,
                )

            # Run full rollout
            rng, _rng = jax.random.split(rng)
            init_obs, env_state = wrapped_env.batch_reset(_rng)
            init_dones = {
                agent: jnp.zeros((config["NUM_ENVS"]), dtype=bool)
                for agent in env.agents + ["__all__"]
            }
            init_hs = ScannedRNN.initialize_carry(
                config["HIDDEN_SIZE"], len(env.agents), config["NUM_ENVS"]
            )
            expl_state = (init_hs, init_obs, init_dones, env_state)
            rng, _rng = jax.random.split(rng)
            _, (timesteps, infos) = jax.lax.scan(
                _step_env,
                (*expl_state, _rng),
                None,
                config["NUM_STEPS"],
            )

            train_state = train_state.replace(
                timesteps=train_state.timesteps
                + config["NUM_STEPS"] * config["NUM_ENVS"]
            )

            # ── BUFFER UPDATE ────────────────────────────────────────────────
            buffer_traj_batch = jax.tree.map(
                lambda x: jnp.swapaxes(x, 0, 1)[:, np.newaxis],
                timesteps,
            )
            buffer_state = buffer.add(buffer_state, buffer_traj_batch)

            # ── NETWORKS UPDATE ──────────────────────────────────────────────
            def _learn_phase(carry, _):

                train_state, rng = carry
                rng, _rng = jax.random.split(rng)
                minibatch = buffer.sample(buffer_state, _rng).experience
                minibatch = jax.tree.map(
                    lambda x: jnp.swapaxes(x[:, 0], 0, 1),
                    minibatch,
                )  # (max_time_steps, batch_size, ...)

                # Preprocess network input
                init_hs = ScannedRNN.initialize_carry(
                    config["HIDDEN_SIZE"],
                    len(env.agents),
                    config["BUFFER_BATCH_SIZE"],
                )
                # (num_agents, timesteps, batch_size, ...)
                _obs = batchify(minibatch.obs)
                _dones = batchify(minibatch.dones)
                _actions = batchify(minibatch.actions)
                _avail_actions = batchify(minibatch.avail_actions)

                # Target Q-values (each agent's target network)
                _, q_next_target = jax.vmap(
                    network.apply, in_axes=(0, 0, 0, 0)
                )(
                    train_state.target_network_params,
                    init_hs,
                    _obs,
                    _dones,
                )  # (num_agents, timesteps, batch_size, num_actions)

                def _loss_fn(params):
                    # Online Q-values (each agent's online network)
                    _, q_vals = jax.vmap(
                        network.apply, in_axes=(0, 0, 0, 0)
                    )(
                        params, init_hs, _obs, _dones,
                    )  # (num_agents, timesteps, batch_size, num_actions)

                    # Q-values of chosen actions
                    chosen_action_q_vals = jnp.take_along_axis(
                        q_vals,
                        _actions[..., np.newaxis],
                        axis=-1,
                    ).squeeze(-1)  # (N, T, B)

                    # Double DQN: action selection from online network
                    unavailable_actions = 1 - _avail_actions
                    valid_q_vals = q_vals - (unavailable_actions * 1e10)

                    # Evaluate selected actions using target network
                    q_next = jnp.take_along_axis(
                        q_next_target,
                        jnp.argmax(valid_q_vals, axis=-1)[..., np.newaxis],
                        axis=-1,
                    ).squeeze(-1)  # (N, T, B)

                    # Per-agent TD target using global team reward
                    # rewards["__all__"]: (T, B) — broadcasts over agent dim
                    targets = (
                        minibatch.rewards["__all__"][:-1]
                        + (1 - minibatch.dones["__all__"][:-1])
                        * config["GAMMA"]
                        * q_next[:, 1:]
                    )  # (N, T-1, B)

                    # MSE loss averaged over agents, time, batch
                    loss = jnp.mean(
                        (chosen_action_q_vals[:, :-1]
                         - jax.lax.stop_gradient(targets)) ** 2
                    )

                    return loss, chosen_action_q_vals.mean()

                (loss, qvals), grads = jax.value_and_grad(
                    _loss_fn, has_aux=True
                )(train_state.params)
                train_state = train_state.apply_gradients(grads=grads)

                # ── GOSSIP STEP: θ_i ← Σ_j W[i,j] θ_j ──────────────────────
                new_params = gossip_step(train_state.params, gossip_matrix)
                train_state = train_state.replace(params=new_params)

                train_state = train_state.replace(
                    grad_steps=train_state.grad_steps + 1,
                )
                return (train_state, rng), (loss, qvals)

            rng, _rng = jax.random.split(rng)
            is_learn_time = (
                buffer.can_sample(buffer_state)
            ) & (
                train_state.timesteps > config["LEARNING_STARTS"]
            )
            (train_state, rng), (loss, qvals) = jax.lax.cond(
                is_learn_time,
                lambda train_state, rng: jax.lax.scan(
                    _learn_phase,
                    (train_state, rng),
                    None,
                    config["NUM_EPOCHS"],
                ),
                lambda train_state, rng: (
                    (train_state, rng),
                    (
                        jnp.zeros(config["NUM_EPOCHS"]),
                        jnp.zeros(config["NUM_EPOCHS"]),
                    ),
                ),
                train_state,
                _rng,
            )

            # ── Target network update ────────────────────────────────────────
            train_state = jax.lax.cond(
                train_state.n_updates % config["TARGET_UPDATE_INTERVAL"] == 0,
                lambda ts: ts.replace(
                    target_network_params=optax.incremental_update(
                        ts.params, ts.target_network_params, config["TAU"]
                    )
                ),
                lambda ts: ts,
                operand=train_state,
            )

            # ── UPDATE METRICS ───────────────────────────────────────────────
            train_state = train_state.replace(
                n_updates=train_state.n_updates + 1
            )
            metrics = {
                "env_step": train_state.timesteps,
                "update_steps": train_state.n_updates,
                "grad_steps": train_state.grad_steps,
                "loss": loss.mean(),
                "qvals": qvals.mean(),
            }
            metrics.update(jax.tree.map(lambda x: x.mean(), infos))

            # Test during training
            if config.get("TEST_DURING_TRAINING", True):
                rng, _rng = jax.random.split(rng)
                test_state = jax.lax.cond(
                    train_state.n_updates
                    % int(config["NUM_UPDATES"] * config["TEST_INTERVAL"])
                    == 0,
                    lambda _: get_greedy_metrics(_rng, train_state),
                    lambda _: test_state,
                    operand=None,
                )
                metrics.update(
                    {"test_" + k: v for k, v in test_state.items()}
                )

            # Wandb logging
            if config["WANDB_MODE"] != "disabled":

                def callback(metrics, original_seed):
                    if config.get("WANDB_LOG_ALL_SEEDS", False):
                        metrics.update(
                            {
                                f"rng{int(original_seed)}/{k}": v
                                for k, v in metrics.items()
                            }
                        )
                    wandb.log(metrics)

                jax.debug.callback(callback, metrics, original_seed)

            runner_state = (train_state, buffer_state, test_state, rng)

            return runner_state, None

        # ══════════════════════════════════════════════════════════════════════
        # Greedy evaluation
        # ══════════════════════════════════════════════════════════════════════

        def get_greedy_metrics(rng, train_state):
            if not config.get("TEST_DURING_TRAINING", True):
                return None

            params = train_state.params  # stacked per-agent params

            def _greedy_env_step(step_state, unused):
                params, env_state, last_obs, last_dones, hstate, rng = (
                    step_state
                )
                rng, key_s = jax.random.split(rng)
                _obs = batchify(last_obs)[:, np.newaxis]
                _dones = batchify(last_dones)[:, np.newaxis]
                hstate, q_vals = jax.vmap(
                    network.apply, in_axes=(0, 0, 0, 0)
                )(params, hstate, _obs, _dones)
                q_vals = q_vals.squeeze(axis=1)
                valid_actions = test_env.get_valid_actions(env_state.env_state)
                actions = get_greedy_actions(
                    q_vals, batchify(valid_actions)
                )
                actions = unbatchify(actions)
                obs, env_state, rewards, dones, infos = test_env.batch_step(
                    key_s, env_state, actions
                )
                step_state = (
                    params,
                    env_state,
                    obs,
                    dones,
                    hstate,
                    rng,
                )
                return step_state, (rewards, dones, infos)

            rng, _rng = jax.random.split(rng)
            init_obs, env_state = test_env.batch_reset(_rng)
            init_dones = {
                agent: jnp.zeros((config["TEST_NUM_ENVS"]), dtype=bool)
                for agent in env.agents + ["__all__"]
            }
            rng, _rng = jax.random.split(rng)
            hstate = ScannedRNN.initialize_carry(
                config["HIDDEN_SIZE"],
                len(env.agents),
                config["TEST_NUM_ENVS"],
            )
            step_state = (
                params,
                env_state,
                init_obs,
                init_dones,
                hstate,
                _rng,
            )
            step_state, (rewards, dones, infos) = jax.lax.scan(
                _greedy_env_step,
                step_state,
                None,
                config["TEST_NUM_STEPS"],
            )
            metrics = jax.tree.map(
                lambda x: jnp.nanmean(
                    jnp.where(
                        infos["returned_episode"],
                        x,
                        jnp.nan,
                    )
                ),
                infos,
            )
            return metrics

        # ── Initial test state ───────────────────────────────────────────────
        rng, _rng = jax.random.split(rng)
        test_state = get_greedy_metrics(_rng, train_state)

        # ── Main training scan ───────────────────────────────────────────────
        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, buffer_state, test_state, _rng)

        # Support chunked training: resume from external runner_state
        if initial_runner_state is not None:
            runner_state = initial_runner_state

        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )

        return {"runner_state": runner_state, "metrics": metrics}

    return train
