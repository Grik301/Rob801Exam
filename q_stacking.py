#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _early_configure_mujoco_backend(argv: Sequence[str]) -> None:
    chosen_backend = None
    wants_video = False
    for idx, token in enumerate(argv):
        if token == "--video-output":
            wants_video = True
        if token == "--mujoco-gl" and idx + 1 < len(argv):
            chosen_backend = str(argv[idx + 1])
    if chosen_backend is None and wants_video:
        chosen_backend = "egl"
    if chosen_backend:
        os.environ["MUJOCO_GL"] = chosen_backend
        if chosen_backend == "osmesa":
            os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")


_early_configure_mujoco_backend(sys.argv[1:])

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pomcp_stacking import (  # noqa: E402
    DEFAULT_OBSERVATION_NOISE,
    HORIZON,
    INITIAL_STATE,
    STACKING_ACTIONS,
    TIMEOUT_REWARD,
    StackingEpisodeResult,
    add_replay_args,
    first_valid_action,
    replay_or_record_episode,
    run_stacking_episode,
    stacking_transition,
    summarize_records,
    write_episode_json,
    write_summary_csv,
    write_summary_text,
    write_trial_records_csv,
)


QKey = Tuple[int, Tuple[str, ...]]
QTable = Dict[QKey, np.ndarray]


def _epsilon_for_episode(episode_idx: int, num_episodes: int, epsilon_start: float, epsilon_end: float) -> float:
    return float(
        epsilon_end
        + (epsilon_start - epsilon_end) * max(0.0, (num_episodes - episode_idx - 1) / max(num_episodes - 1, 1))
    )


def _ensure_state(q_table: QTable, state_key: QKey) -> np.ndarray:
    if state_key not in q_table:
        q_table[state_key] = np.zeros(len(STACKING_ACTIONS), dtype=float)
    return q_table[state_key]


def _sample_epsilon_greedy_action(q_values: np.ndarray, epsilon: float, rng: np.random.Generator) -> str:
    if float(epsilon) > 0.0 and float(rng.random()) < float(epsilon):
        return str(rng.choice(STACKING_ACTIONS))
    return STACKING_ACTIONS[int(np.argmax(q_values))]


def q_policy_action(
    state: Tuple[str, ...],
    step_index: int,
    q_table: QTable,
    epsilon: float,
    rng: np.random.Generator,
) -> str:
    state_key = (int(step_index), tuple(state))
    q_values = q_table.get(state_key)
    if q_values is None:
        return first_valid_action(state)
    return _sample_epsilon_greedy_action(q_values, epsilon, rng)


def train_q_learning(
    num_episodes: int,
    seed: int = 0,
    alpha: float = 0.25,
    gamma: float = 0.95,
    epsilon_start: float = 0.40,
    epsilon_end: float = 0.05,
    horizon: int = HORIZON,
) -> Tuple[QTable, List[Dict[str, float]]]:
    rng = np.random.default_rng(int(seed))
    q_table: QTable = {}
    history: List[Dict[str, float]] = []

    for episode_idx in range(int(num_episodes)):
        state = INITIAL_STATE
        total_reward = 0.0
        epsilon = _epsilon_for_episode(episode_idx, int(num_episodes), float(epsilon_start), float(epsilon_end))

        for step_index in range(int(horizon)):
            state_key = (step_index, tuple(state))
            q_values = _ensure_state(q_table, state_key)
            action = q_policy_action(state, step_index, q_table, epsilon, rng)
            action_idx = STACKING_ACTIONS.index(action)
            transition = stacking_transition(state, action)
            reward = float(transition.reward)
            done = bool(transition.done)
            if not done and step_index == int(horizon) - 1:
                reward += TIMEOUT_REWARD
                done = True

            target = reward
            if not done:
                next_state_key = (step_index + 1, tuple(transition.next_state))
                next_q_values = _ensure_state(q_table, next_state_key)
                target += float(gamma) * float(np.max(next_q_values))
            q_values[action_idx] = (1.0 - float(alpha)) * q_values[action_idx] + float(alpha) * target

            total_reward += reward
            state = transition.next_state
            if done:
                break

        history.append(
            {
                "episode": float(episode_idx),
                "epsilon": float(epsilon),
                "total_reward": float(total_reward),
            }
        )
    return q_table, history


def save_q_table(path: Path, q_table: QTable) -> None:
    payload = {
        "task": "stacking",
        "actions": list(STACKING_ACTIONS),
        "states": {
            f"{step}|{'/'.join(state)}": values.tolist()
            for (step, state), values in sorted(q_table.items(), key=lambda item: (item[0][0], item[0][1]))
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_q_table(path: Path) -> QTable:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("task", "")).lower() != "stacking":
        raise ValueError(f"Q-table task mismatch: expected stacking, found {payload.get('task')!r}")
    actions = tuple(payload.get("actions", []))
    if actions != STACKING_ACTIONS:
        raise ValueError(f"Q-table action mismatch: expected {STACKING_ACTIONS}, found {actions}")
    q_table: QTable = {}
    for key, values in payload["states"].items():
        step_text, state_text = str(key).split("|", maxsplit=1)
        q_table[(int(step_text), tuple(state_text.split("/")))] = np.asarray(values, dtype=float)
    return q_table


def write_training_history_csv(path: Path, history: Sequence[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["episode", "epsilon", "total_reward"])
        writer.writeheader()
        writer.writerows(history)


def _train_or_load_q_table(args: argparse.Namespace) -> Tuple[QTable, List[Dict[str, float]], Path]:
    output_dir = Path(args.output_dir)
    q_table_path = Path(args.q_table) if getattr(args, "q_table", None) else output_dir / "stacking_q_table.json"
    if q_table_path.exists() and not bool(getattr(args, "retrain", False)):
        return load_q_table(q_table_path), [], q_table_path

    q_table, history = train_q_learning(
        num_episodes=int(args.train_episodes),
        seed=int(args.train_seed),
        alpha=float(args.alpha),
        gamma=float(args.gamma),
        epsilon_start=float(args.epsilon_start),
        epsilon_end=float(args.epsilon_end),
        horizon=int(args.horizon),
    )
    save_q_table(q_table_path, q_table)
    write_training_history_csv(output_dir / "stacking_q_training.csv", history)
    return q_table, history, q_table_path


def make_q_policy(q_table: QTable, epsilon: float = 0.0):
    return lambda state, step, actions, observations, rng: q_policy_action(
        state=state,
        step_index=step,
        q_table=q_table,
        epsilon=float(epsilon),
        rng=rng,
    )


def _print_episode_summary(episode: StackingEpisodeResult) -> None:
    print(
        json.dumps(
            {
                "task": episode.task,
                "policy": episode.policy,
                "seed": episode.seed,
                "observation_noise": episode.observation_noise,
                "total_reward": episode.total_reward,
                "success": episode.success,
                "invalid_actions": episode.invalid_actions,
                "episode_length": episode.episode_length,
                "actions": episode.actions,
                "observations": episode.observations,
                "state_sequence": episode.state_sequence,
            },
            indent=2,
        )
    )


def _train_cli(args: argparse.Namespace) -> int:
    q_table, history, q_table_path = _train_or_load_q_table(args)
    if history:
        print(f"Trained stacking Q-learning for {args.train_episodes} episodes.")
    else:
        print("Loaded existing stacking Q-table.")
    print(f"Q-table path: {q_table_path}")
    print(f"Stored {len(q_table)} time-indexed stacking states.")
    return 0


def _run_cli(args: argparse.Namespace) -> int:
    q_table, _history, q_table_path = _train_or_load_q_table(args)
    print(f"Q-table path: {q_table_path}")
    episode = run_stacking_episode(
        "qlearning",
        make_q_policy(q_table, epsilon=0.0),
        seed=int(args.seed),
        horizon=int(args.horizon),
        observation_noise=float(args.observation_noise),
    )
    _print_episode_summary(episode)
    output_dir = Path(args.output_dir)
    write_episode_json(output_dir / f"stacking_qlearning_seed{args.seed}.json", episode)
    replay_or_record_episode(episode, args)
    return 0


def _evaluate_cli(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    q_table, history, q_table_path = _train_or_load_q_table(args)
    if history:
        print(f"Trained stacking Q-learning; saved Q-table to {q_table_path}")

    seeds = [int(args.seed_offset) + idx for idx in range(int(args.test_episodes))]
    episodes = [
        run_stacking_episode(
            "qlearning",
            make_q_policy(q_table, epsilon=0.0),
            seed=seed,
            horizon=int(args.horizon),
            observation_noise=float(args.observation_noise),
        )
        for seed in seeds
    ]
    summary_rows = summarize_records(episodes)
    write_trial_records_csv(output_dir / "stacking_qlearning_trials.csv", episodes)
    write_summary_csv(output_dir / "stacking_qlearning_summary.csv", summary_rows)
    write_summary_text(output_dir / "stacking_qlearning_summary.txt", summary_rows)
    if episodes:
        write_episode_json(output_dir / f"stacking_qlearning_representative_seed{episodes[0].seed}.json", episodes[0])
    simulation_rows: List[Dict[str, str | int | float]] = []
    if getattr(args, "simulate_headless", False):
        for episode in episodes:
            try:
                row = replay_or_record_episode(episode, args)
                if row is not None:
                    simulation_rows.append(row)
            except Exception as exc:
                simulation_rows.append(
                    {
                        "task": episode.task,
                        "policy": episode.policy,
                        "seed": int(episode.seed),
                        "simulation_success": 0,
                        "max_position_error": "",
                        "error": str(exc),
                        "final_positions": "",
                    }
                )
        if simulation_rows:
            simulation_path = output_dir / "stacking_qlearning_simulation_trials.csv"
            with simulation_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(simulation_rows[0].keys()))
                writer.writeheader()
                writer.writerows(simulation_rows)
    print("Saved:")
    print(f"  {output_dir / 'stacking_qlearning_trials.csv'}")
    print(f"  {output_dir / 'stacking_qlearning_summary.csv'}")
    print(f"  {output_dir / 'stacking_qlearning_summary.txt'}")
    if simulation_rows:
        print(f"  {output_dir / 'stacking_qlearning_simulation_trials.csv'}")
    print(json.dumps(summary_rows, indent=2))
    return 0


def _add_learning_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-episodes", type=int, default=2000)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=0.40)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--output-dir", type=str, default=str(SCRIPT_DIR / "results"))
    parser.add_argument("--q-table", type=str, default=None)
    parser.add_argument("--retrain", action="store_true", help="Ignore an existing Q-table and train a new one.")


def _add_observation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--observation-noise", type=float, default=DEFAULT_OBSERVATION_NOISE)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Franka cube stacking with tabular Q-learning")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_parser = subparsers.add_parser("train", help="Train the stacking Q-table")
    _add_learning_args(train_parser)
    train_parser.set_defaults(func=_train_cli)

    run_parser = subparsers.add_parser("run", help="Run one stacking episode with the learned policy")
    run_parser.add_argument("--seed", type=int, default=0)
    _add_learning_args(run_parser)
    _add_observation_args(run_parser)
    add_replay_args(run_parser)
    run_parser.set_defaults(func=_run_cli)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the learned stacking policy")
    eval_parser.add_argument("--test-episodes", "--episodes", dest="test_episodes", type=int, default=20)
    eval_parser.add_argument("--seed-offset", type=int, default=0)
    _add_learning_args(eval_parser)
    _add_observation_args(eval_parser)
    eval_parser.add_argument(
        "--simulate-headless",
        action="store_true",
        help="Replay each evaluated episode in MuJoCo without opening the viewer.",
    )
    eval_parser.add_argument("--dry-run", action="store_true", help="Build the runtime scene without launching the viewer.")
    eval_parser.add_argument("--cube-size", type=float, default=0.044)
    eval_parser.add_argument("--hover-height", type=float, default=0.13)
    eval_parser.add_argument("--realtime-scale", type=float, default=1.0)
    eval_parser.add_argument("--mujoco-gl", type=str, default=None)
    eval_parser.add_argument("--keep-runtime-xml", action="store_true")
    eval_parser.add_argument("--return-home-at-end", action="store_true")
    eval_parser.set_defaults(func=_evaluate_cli)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
