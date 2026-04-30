#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _early_configure_mujoco_backend(argv: Sequence[str]) -> None:
    chosen_backend: Optional[str] = None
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
POMCT_DIR = SCRIPT_DIR / "POMCT"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mujoco_common import (  # noqa: E402
    CUBE_STACK_GAP,
    GRIPPER_OPEN_CTRL,
    HOME_Q,
    TABLE_TOP_Z,
    TaskSceneSpec,
)
from mujoco_ik import current_place_position_for_destination, plan_pick_and_place_waypoints  # noqa: E402
from mujoco_replay import execute_pick, execute_place, hold_current_pose, play_motion_knots, MotionKnot  # noqa: E402
from mujoco_scene import (  # noqa: E402
    arm_configuration,
    configure_mujoco_backend,
    create_runtime_scene_xml,
    cube_positions_from_scene,
    initialize_scene,
    load_scene_handles,
    region_layout,
    runtime_temp_paths,
)


CUBES: Tuple[str, ...] = ("obj1", "obj2", "obj3")
SUPPORT_TABLE = "table"
SUPPORT_GOAL = "goal"
STACK_BASE_REGION = "stack_base"
INITIAL_STATE: Tuple[str, ...] = (SUPPORT_TABLE, SUPPORT_TABLE, SUPPORT_TABLE)
GOAL_STATE: Tuple[str, ...] = (SUPPORT_GOAL, "obj1", "obj2")
STACKING_ACTIONS: Tuple[str, ...] = (
    "place_obj1_on_goal",
    "place_obj2_on_obj1",
    "place_obj3_on_obj2",
)
ACTION_TO_MOVE: Dict[str, Tuple[str, str]] = {
    "place_obj1_on_goal": ("obj1", SUPPORT_GOAL),
    "place_obj2_on_obj1": ("obj2", "obj1"),
    "place_obj3_on_obj2": ("obj3", "obj2"),
}
HORIZON = 5
STEP_COST = -0.10
VALID_MOVE_REWARD = 1.0
GOAL_REWARD = 20.0
INVALID_ACTION_REWARD = -4.0
TIMEOUT_REWARD = -10.0
DEFAULT_OBSERVATION_NOISE = 0.05
NOISY_OBSERVATION = "noisy:ambiguous_stack_sensor"
OBSERVATION_SPACE: Tuple[str, ...] = (
    "placed:obj1:on:goal",
    "placed:obj2:on:obj1",
    "stack_complete",
    "invalid:unknown_action",
    "invalid:stack_already_complete",
    "invalid:cube_already_on_requested_support",
    "invalid:cube_is_not_clear",
    "invalid:support_cube_is_not_in_goal_stack",
    "invalid:support_cube_is_not_clear",
    NOISY_OBSERVATION,
)
STACKING_TABLE_RGBA = "0.16 0.20 0.22 1"
STACKING_CUBE_RGBA: Dict[str, str] = {
    "obj1": "0.08 0.40 0.92 1",
    "obj2": "0.95 0.52 0.12 1",
    "obj3": "0.30 0.72 0.32 1",
}


@dataclass(frozen=True)
class StackingTransition:
    next_state: Tuple[str, ...]
    reward: float
    observation: str
    done: bool
    success: bool
    valid: bool
    reason: str


@dataclass
class StackingStepRecord:
    step_index: int
    action: str
    observation: str
    reward: float
    state_before: Dict[str, str]
    state_after: Dict[str, str]
    valid: bool
    reason: str


@dataclass
class StackingEpisodeResult:
    task: str
    policy: str
    seed: int
    observation_noise: float
    total_reward: float
    success: bool
    invalid_actions: int
    episode_length: int
    actions: List[str]
    observations: List[str]
    state_sequence: List[Dict[str, str]]
    step_records: List[StackingStepRecord]


def stacking_scene_spec() -> TaskSceneSpec:
    return TaskSceneSpec(
        task_name="stacking",
        cube_names=CUBES,
        region_positions={
            "src_obj1": (0.42, 0.22),
            "src_obj2": (0.42, 0.00),
            "src_obj3": (0.42, -0.22),
            STACK_BASE_REGION: (0.72, 0.00),
        },
        region_types={
            "src_obj1": "source",
            "src_obj2": "source",
            "src_obj3": "source",
            STACK_BASE_REGION: "goal",
        },
        initial_cube_regions={
            "obj1": "src_obj1",
            "obj2": "src_obj2",
            "obj3": "src_obj3",
        },
        inspect_targets={},
        commit_destinations={
            "place_obj1_on_goal": STACK_BASE_REGION,
            "place_obj2_on_obj1": "obj1",
            "place_obj3_on_obj2": "obj2",
        },
    )


def encode_state(state: Tuple[str, ...]) -> str:
    return "|".join(state)


def decode_state(encoded: str) -> Tuple[str, ...]:
    parts = tuple(str(encoded).split("|"))
    if len(parts) != len(CUBES):
        raise ValueError(f"Bad stacking state encoding {encoded!r}")
    return parts


def state_dict(state: Tuple[str, ...]) -> Dict[str, str]:
    return {cube: support for cube, support in zip(CUBES, state)}


def is_goal_state(state: Tuple[str, ...]) -> bool:
    return tuple(state) == GOAL_STATE


def first_valid_action(state: Tuple[str, ...]) -> str:
    for action in STACKING_ACTIONS:
        if validate_action(state, action)[0]:
            return action
    return STACKING_ACTIONS[0]


def _load_pomcp_class():
    if str(POMCT_DIR) not in sys.path:
        sys.path.insert(0, str(POMCT_DIR))
    from pomcp import POMCP  # type: ignore

    return POMCP


def _cube_index(cube_name: str) -> int:
    return CUBES.index(cube_name)


def _is_clear(state: Tuple[str, ...], cube_name: str) -> bool:
    return cube_name not in state


def validate_action(state: Tuple[str, ...], action: str) -> Tuple[bool, str]:
    if action not in ACTION_TO_MOVE:
        return False, "unknown_action"
    if is_goal_state(state):
        return False, "stack_already_complete"

    cube_name, support = ACTION_TO_MOVE[action]
    cube_idx = _cube_index(cube_name)
    if state[cube_idx] == support:
        return False, "cube_already_on_requested_support"
    if not _is_clear(state, cube_name):
        return False, "cube_is_not_clear"

    if support == SUPPORT_GOAL:
        return True, "valid"

    support_idx = _cube_index(support)
    required_support = GOAL_STATE[support_idx]
    if state[support_idx] != required_support:
        return False, "support_cube_is_not_in_goal_stack"
    if not _is_clear(state, support):
        return False, "support_cube_is_not_clear"
    return True, "valid"


def stacking_transition(state: Tuple[str, ...], action: str) -> StackingTransition:
    valid, reason = validate_action(state, action)
    if not valid:
        return StackingTransition(
            next_state=state,
            reward=INVALID_ACTION_REWARD,
            observation=f"invalid:{reason}",
            done=False,
            success=False,
            valid=False,
            reason=reason,
        )

    cube_name, support = ACTION_TO_MOVE[action]
    next_state = list(state)
    next_state[_cube_index(cube_name)] = support
    next_state_tuple = tuple(next_state)
    success = is_goal_state(next_state_tuple)
    reward = STEP_COST + VALID_MOVE_REWARD + (GOAL_REWARD if success else 0.0)
    observation = "stack_complete" if success else f"placed:{cube_name}:on:{support}"
    return StackingTransition(
        next_state=next_state_tuple,
        reward=float(reward),
        observation=observation,
        done=success,
        success=success,
        valid=True,
        reason="valid",
    )


def noisy_observation(observation: str, rng, observation_noise: float) -> str:
    noise = float(np.clip(observation_noise, 0.0, 1.0))
    if noise <= 0.0 or float(rng.random()) >= noise:
        return observation
    return NOISY_OBSERVATION


def run_stacking_episode(
    policy_name: str,
    policy_fn: Callable[[Tuple[str, ...], int, Sequence[str], Sequence[str], np.random.Generator], str],
    seed: int,
    horizon: int = HORIZON,
    observation_noise: float = DEFAULT_OBSERVATION_NOISE,
) -> StackingEpisodeResult:
    rng = np.random.default_rng(int(seed))
    state = INITIAL_STATE
    total_reward = 0.0
    success = False
    actions: List[str] = []
    observations: List[str] = []
    state_sequence: List[Dict[str, str]] = [state_dict(state)]
    step_records: List[StackingStepRecord] = []

    for step_index in range(int(horizon)):
        action = str(policy_fn(state, step_index, actions, observations, rng))
        if action not in STACKING_ACTIONS:
            raise ValueError(f"Policy returned unsupported stacking action {action!r}")

        transition = stacking_transition(state, action)
        reward = float(transition.reward)
        observation = noisy_observation(transition.observation, rng, observation_noise)
        done = bool(transition.done)
        success = bool(transition.success)
        if not done and step_index == int(horizon) - 1:
            reward += TIMEOUT_REWARD
            observation = f"{observation}|timeout"
            done = True

        total_reward += reward
        actions.append(action)
        observations.append(observation)
        step_records.append(
            StackingStepRecord(
                step_index=step_index,
                action=action,
                observation=observation,
                reward=reward,
                state_before=state_dict(state),
                state_after=state_dict(transition.next_state),
                valid=bool(transition.valid),
                reason=transition.reason,
            )
        )
        state = transition.next_state
        state_sequence.append(state_dict(state))
        if done:
            break

    invalid_actions = sum(1 for record in step_records if not record.valid)
    return StackingEpisodeResult(
        task="stacking",
        policy=policy_name,
        seed=int(seed),
        observation_noise=float(observation_noise),
        total_reward=float(total_reward),
        success=bool(success),
        invalid_actions=int(invalid_actions),
        episode_length=len(actions),
        actions=actions,
        observations=observations,
        state_sequence=state_sequence,
        step_records=step_records,
    )


def pomcp_generator(
    encoded_state: str,
    action: str,
    observation_noise: float = DEFAULT_OBSERVATION_NOISE,
) -> Tuple[str, str, float]:
    state = decode_state(str(encoded_state))
    if is_goal_state(state):
        return encode_state(state), noisy_observation("stack_complete", np.random, observation_noise), 0.0
    transition = stacking_transition(state, str(action))
    observation = noisy_observation(transition.observation, np.random, observation_noise)
    return encode_state(transition.next_state), observation, float(transition.reward)


def pomcp_action(
    state: Tuple[str, ...],
    step_index: int,
    action_history: Sequence[str],
    observation_history: Sequence[str],
    rng: np.random.Generator,
    simulations: int,
    particles: int,
    gamma: float,
    exploration: float,
    threshold: float,
    observation_noise: float,
) -> str:
    del action_history, observation_history
    np.random.seed(int(rng.integers(0, np.iinfo(np.uint32).max)) + int(step_index))
    encoded_state = encode_state(state)
    pomcp_class = _load_pomcp_class()

    def generator(encoded_sample: str, action_sample: str) -> Tuple[str, str, float]:
        return pomcp_generator(encoded_sample, action_sample, observation_noise=observation_noise)

    solver = pomcp_class(
        generator=generator,
        gamma=float(gamma),
        c=float(exploration),
        threshold=float(threshold),
        timeout=int(simulations),
        no_particles=int(particles),
    )
    solver.initialize([encoded_state], STACKING_ACTIONS, OBSERVATION_SPACE)
    solver.tree.nodes[-1][4] = [encoded_state for _ in range(max(1, int(particles)))]
    action = solver.Search()
    if action not in STACKING_ACTIONS or not validate_action(state, str(action))[0]:
        return first_valid_action(state)
    return str(action)


def make_pomcp_policy(args: argparse.Namespace):
    return lambda state, step, actions, observations, rng: pomcp_action(
        state=state,
        step_index=step,
        action_history=actions,
        observation_history=observations,
        rng=rng,
        simulations=int(args.simulations),
        particles=int(args.particles),
        gamma=float(args.gamma),
        exploration=float(args.exploration),
        threshold=float(args.threshold),
        observation_noise=float(args.observation_noise),
    )


def write_episode_json(path: Path, episode: StackingEpisodeResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(episode), indent=2), encoding="utf-8")


def _episode_csv_row(episode: StackingEpisodeResult) -> Dict[str, str | int | float]:
    return {
        "task": episode.task,
        "policy": episode.policy,
        "seed": episode.seed,
        "observation_noise": episode.observation_noise,
        "total_reward": episode.total_reward,
        "success": int(episode.success),
        "invalid_actions": episode.invalid_actions,
        "episode_length": episode.episode_length,
        "actions": " | ".join(episode.actions),
        "observations": " | ".join(episode.observations),
        "state_sequence": json.dumps(episode.state_sequence),
    }


def write_trial_records_csv(path: Path, episodes: Sequence[StackingEpisodeResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_episode_csv_row(episode) for episode in episodes]
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_records(episodes: Sequence[StackingEpisodeResult]) -> List[Dict[str, float | str]]:
    grouped: Dict[str, List[StackingEpisodeResult]] = {}
    for episode in episodes:
        grouped.setdefault(episode.policy, []).append(episode)
    rows: List[Dict[str, float | str]] = []
    for policy_name, policy_episodes in sorted(grouped.items()):
        rows.append(
            {
                "task": "stacking",
                "policy": policy_name,
                "episodes": len(policy_episodes),
                "average_total_reward": float(np.mean([episode.total_reward for episode in policy_episodes])),
                "success_rate": float(np.mean([1.0 if episode.success else 0.0 for episode in policy_episodes])),
                "average_invalid_actions": float(np.mean([episode.invalid_actions for episode in policy_episodes])),
                "average_episode_length": float(np.mean([episode.episode_length for episode in policy_episodes])),
            }
        )
    return rows


def write_summary_csv(path: Path, summary_rows: Sequence[Dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not summary_rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)


def write_summary_text(path: Path, summary_rows: Sequence[Dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Cube stacking results",
        "=====================",
        "",
        "policy | episodes | avg_reward | success_rate | avg_invalid | avg_len",
        "------ | -------- | ---------- | ------------ | ----------- | -------",
    ]
    for row in summary_rows:
        lines.append(
            f"{row['policy']} | {row['episodes']} | "
            f"{float(row['average_total_reward']):.3f} | "
            f"{float(row['success_rate']):.3f} | "
            f"{float(row['average_invalid_actions']):.3f} | "
            f"{float(row['average_episode_length']):.3f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def _apply_default_camera(camera) -> None:
    import mujoco  # type: ignore

    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 118.0
    camera.elevation = -28.0
    camera.distance = 1.7
    camera.lookat[:] = np.asarray([0.58, 0.0, 0.30], dtype=float)


class OffscreenVideoRecorder:
    def __init__(self, scene, output_path: Path, width: int, height: int, fps: float) -> None:
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for --video-output.") from exc
        import mujoco  # type: ignore

        self.scene = scene
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frame_dt = 1.0 / max(self.fps, 1e-6)
        self.next_frame_time = 0.0
        self.cv2 = cv2
        self.renderer = mujoco.Renderer(scene.model, height=self.height, width=self.width)
        self.camera = mujoco.MjvCamera()
        _apply_default_camera(self.camera)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {self.output_path}")

    def _write_frame(self) -> None:
        self.renderer.update_scene(self.scene.data, camera=self.camera)
        rgb = self.renderer.render()
        bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
        self.writer.write(bgr)

    def sync(self) -> None:
        current_time = float(self.scene.data.time)
        while current_time + 1e-9 >= self.next_frame_time:
            self._write_frame()
            self.next_frame_time += self.frame_dt

    def append_hold(self, duration_s: float) -> None:
        frames = max(1, int(round(max(duration_s, 0.0) * self.fps)))
        for _ in range(frames):
            self._write_frame()

    def close(self) -> None:
        self.writer.release()
        self.renderer.close()


class HeadlessReplayHandle:
    def sync(self) -> None:
        return


def apply_stacking_scene_colors(runtime_xml_path: Path) -> None:
    tree = ET.parse(runtime_xml_path)
    root = tree.getroot()
    table_geom = root.find(".//geom[@name='assignment4_table_geom']")
    if table_geom is not None:
        table_geom.set("rgba", STACKING_TABLE_RGBA)
    for cube_name, rgba in STACKING_CUBE_RGBA.items():
        cube_geom = root.find(f".//geom[@name='cube_{cube_name}_geom']")
        if cube_geom is not None:
            cube_geom.set("rgba", rgba)
    tree.write(runtime_xml_path, encoding="unicode")
    runtime_xml_path.write_text(runtime_xml_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")


def execute_stacking_action(
    scene,
    viewer_handle,
    scene_spec: TaskSceneSpec,
    action: str,
    current_q: np.ndarray,
    nominal_q: np.ndarray,
    cube_half_extent: float,
    hover_height: float,
    realtime_scale: float,
) -> np.ndarray:
    cube_name, _support = ACTION_TO_MOVE[action]
    destination = scene_spec.commit_destinations[action]
    cube_positions = cube_positions_from_scene(scene)
    cube = scene.cubes[cube_name]
    pick_pos = cube_positions[cube_name].copy()
    pick_pos[2] = max(float(pick_pos[2]), TABLE_TOP_Z + cube_half_extent)
    place_pos = current_place_position_for_destination(
        destination=destination,
        cube_positions=cube_positions,
        region_xy=region_layout(scene_spec),
        cube_half_extent=cube_half_extent,
    )
    place_ignore_objects = [cube_name]
    if destination in scene.cubes:
        place_ignore_objects.append(destination)
    q_transit, q_hover_pick, q_pick, q_hover_place, q_place = plan_pick_and_place_waypoints(
        scene=scene,
        current_q=current_q,
        nominal_q=nominal_q,
        pick_pos=pick_pos,
        place_pos=place_pos,
        cube_positions=cube_positions,
        cube_half_extent=cube_half_extent,
        hover_height=hover_height,
        pick_ignore_objects=[cube_name],
        place_ignore_objects=place_ignore_objects,
    )
    execute_pick(scene, viewer_handle, cube, q_transit, q_hover_pick, q_pick, pick_pos, cube_half_extent, realtime_scale)
    execute_place(scene, viewer_handle, cube, q_transit, q_hover_place, q_place, place_pos, realtime_scale)
    return arm_configuration(scene)


def execute_stacking_episode_in_viewer(
    episode: StackingEpisodeResult,
    scene,
    viewer_handle,
    scene_spec: TaskSceneSpec,
    cube_half_extent: float,
    hover_height: float,
    realtime_scale: float,
    return_home_at_end: bool = False,
) -> None:
    initialize_scene(scene, scene_spec, cube_half_extent)
    current_q = HOME_Q.copy()
    nominal_q = HOME_Q.copy()
    viewer_handle.sync()
    time.sleep(0.2)

    for record in episode.step_records:
        print(
            f"[STACK] step={record.step_index:02d} "
            f"action={record.action} valid={record.valid} "
            f"obs={record.observation} state={record.state_after}"
        )
        if record.valid:
            current_q = execute_stacking_action(
                scene=scene,
                viewer_handle=viewer_handle,
                scene_spec=scene_spec,
                action=record.action,
                current_q=current_q,
                nominal_q=nominal_q,
                cube_half_extent=cube_half_extent,
                hover_height=hover_height,
                realtime_scale=realtime_scale,
            )
        else:
            hold_current_pose(scene, viewer_handle, 0.4, realtime_scale)
        viewer_handle.sync()
        time.sleep(0.1)

    if return_home_at_end:
        play_motion_knots(scene, viewer_handle, [MotionKnot(HOME_Q, GRIPPER_OPEN_CTRL, 1.4)], realtime_scale)


def replay_or_record_episode(
    episode: StackingEpisodeResult,
    args: argparse.Namespace,
) -> Optional[Dict[str, str | int | float]]:
    if (
        not getattr(args, "simulate", False)
        and not getattr(args, "simulate_headless", False)
        and not getattr(args, "video_output", None)
    ):
        return None

    configure_mujoco_backend(args.mujoco_gl)
    scene_spec = stacking_scene_spec()
    cube_half_extent = 0.5 * float(args.cube_size)
    runtime_xml_path = create_runtime_scene_xml(scene_spec, cube_half_extent)
    apply_stacking_scene_colors(runtime_xml_path)
    try:
        scene = load_scene_handles(scene_spec, runtime_xml_path)
        print(f"MuJoCo runtime scene: {runtime_xml_path}")
        if args.dry_run:
            print("Dry run requested; not launching the viewer.")
            return None

        if getattr(args, "simulate_headless", False):
            execute_stacking_episode_in_viewer(
                episode=episode,
                scene=scene,
                viewer_handle=HeadlessReplayHandle(),
                scene_spec=scene_spec,
                cube_half_extent=cube_half_extent,
                hover_height=float(args.hover_height),
                realtime_scale=float(args.realtime_scale),
                return_home_at_end=bool(args.return_home_at_end),
            )
            final_positions = cube_positions_from_scene(scene)
            base_xy = region_layout(scene_spec)[STACK_BASE_REGION]
            targets = {
                "obj1": np.asarray([base_xy[0], base_xy[1], TABLE_TOP_Z + cube_half_extent], dtype=float),
                "obj2": np.asarray(
                    [base_xy[0], base_xy[1], TABLE_TOP_Z + 3.0 * cube_half_extent + CUBE_STACK_GAP],
                    dtype=float,
                ),
                "obj3": np.asarray(
                    [base_xy[0], base_xy[1], TABLE_TOP_Z + 5.0 * cube_half_extent + 2.0 * CUBE_STACK_GAP],
                    dtype=float,
                ),
            }
            max_error = max(float(np.linalg.norm(final_positions[obj] - targets[obj])) for obj in CUBES)
            compact_positions = {
                obj: [round(float(value), 5) for value in final_positions[obj]]
                for obj in CUBES
            }
            return {
                "task": episode.task,
                "policy": episode.policy,
                "seed": int(episode.seed),
                "simulation_success": int(bool(episode.success) and max_error <= 0.035),
                "max_position_error": float(max_error),
                "error": "",
                "final_positions": json.dumps(compact_positions),
            }

        if args.video_output:
            recorder = OffscreenVideoRecorder(
                scene=scene,
                output_path=Path(args.video_output),
                width=int(args.video_width),
                height=int(args.video_height),
                fps=float(args.video_fps),
            )
            try:
                execute_stacking_episode_in_viewer(
                    episode=episode,
                    scene=scene,
                    viewer_handle=recorder,
                    scene_spec=scene_spec,
                    cube_half_extent=cube_half_extent,
                    hover_height=float(args.hover_height),
                    realtime_scale=float(args.realtime_scale),
                    return_home_at_end=bool(args.return_home_at_end),
                )
                recorder.append_hold(1.0 / max(float(args.realtime_scale), 1e-6))
            finally:
                recorder.close()
            print(f"Saved video to {Path(args.video_output).resolve()}")
            return None

        import mujoco.viewer  # type: ignore

        with mujoco.viewer.launch_passive(scene.model, scene.data, show_left_ui=True, show_right_ui=True) as viewer_handle:
            with viewer_handle.lock():
                _apply_default_camera(viewer_handle.cam)
            execute_stacking_episode_in_viewer(
                episode=episode,
                scene=scene,
                viewer_handle=viewer_handle,
                scene_spec=scene_spec,
                cube_half_extent=cube_half_extent,
                hover_height=float(args.hover_height),
                realtime_scale=float(args.realtime_scale),
                return_home_at_end=bool(args.return_home_at_end),
            )
            end_t = time.perf_counter() + 1.2 / max(float(args.realtime_scale), 1e-6)
            while viewer_handle.is_running() and time.perf_counter() < end_t:
                viewer_handle.sync()
                time.sleep(0.01)
        return None
    finally:
        if not args.keep_runtime_xml:
            for temp_path in runtime_temp_paths(runtime_xml_path):
                if temp_path.exists():
                    temp_path.unlink()
            if runtime_xml_path.parent.exists():
                runtime_xml_path.parent.rmdir()


def _add_planner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--simulations", type=int, default=350)
    parser.add_argument("--particles", type=int, default=80)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--exploration", type=float, default=1.25)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--observation-noise", type=float, default=DEFAULT_OBSERVATION_NOISE)


def add_replay_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--simulate", action="store_true", help="Replay the selected stacking episode in MuJoCo.")
    parser.add_argument("--dry-run", action="store_true", help="Build the runtime scene without launching the viewer.")
    parser.add_argument("--cube-size", type=float, default=0.044)
    parser.add_argument("--hover-height", type=float, default=0.13)
    parser.add_argument("--realtime-scale", type=float, default=1.0)
    parser.add_argument("--mujoco-gl", type=str, default=None)
    parser.add_argument("--keep-runtime-xml", action="store_true")
    parser.add_argument("--return-home-at-end", action="store_true")
    parser.add_argument("--video-output", type=str, default=None)
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-fps", type=float, default=30.0)


def _run_cli(args: argparse.Namespace) -> int:
    policy = make_pomcp_policy(args)
    episode = run_stacking_episode(
        "pomcp",
        policy,
        seed=int(args.seed),
        horizon=int(args.horizon),
        observation_noise=float(args.observation_noise),
    )
    _print_episode_summary(episode)

    output_dir = Path(args.output_dir)
    write_episode_json(output_dir / f"stacking_pomcp_seed{args.seed}.json", episode)
    replay_or_record_episode(episode, args)
    return 0


def _evaluate_cli(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = make_pomcp_policy(args)
    seeds = [int(args.seed_offset) + idx for idx in range(int(args.episodes))]
    episodes = [
        run_stacking_episode(
            "pomcp",
            policy,
            seed=seed,
            horizon=int(args.horizon),
            observation_noise=float(args.observation_noise),
        )
        for seed in seeds
    ]
    summary_rows = summarize_records(episodes)
    write_trial_records_csv(output_dir / "stacking_pomcp_trials.csv", episodes)
    write_summary_csv(output_dir / "stacking_pomcp_summary.csv", summary_rows)
    write_summary_text(output_dir / "stacking_pomcp_summary.txt", summary_rows)
    if episodes:
        write_episode_json(output_dir / f"stacking_pomcp_representative_seed{episodes[0].seed}.json", episodes[0])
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
            simulation_path = output_dir / "stacking_pomcp_simulation_trials.csv"
            with simulation_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(simulation_rows[0].keys()))
                writer.writeheader()
                writer.writerows(simulation_rows)
    print("Saved:")
    print(f"  {output_dir / 'stacking_pomcp_trials.csv'}")
    print(f"  {output_dir / 'stacking_pomcp_summary.csv'}")
    print(f"  {output_dir / 'stacking_pomcp_summary.txt'}")
    if simulation_rows:
        print(f"  {output_dir / 'stacking_pomcp_simulation_trials.csv'}")
    print(json.dumps(summary_rows, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Franka cube stacking with POMCP/MCTS")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    run_parser = subparsers.add_parser("run", help="Plan and run one stacking episode")
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument("--horizon", type=int, default=HORIZON)
    run_parser.add_argument("--output-dir", type=str, default=str(SCRIPT_DIR / "results"))
    _add_planner_args(run_parser)
    add_replay_args(run_parser)
    run_parser.set_defaults(func=_run_cli)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the POMCP/MCTS stacking planner")
    eval_parser.add_argument("--episodes", type=int, default=20)
    eval_parser.add_argument("--seed-offset", type=int, default=0)
    eval_parser.add_argument("--horizon", type=int, default=HORIZON)
    eval_parser.add_argument("--output-dir", type=str, default=str(SCRIPT_DIR / "results"))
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
    _add_planner_args(eval_parser)
    eval_parser.set_defaults(func=_evaluate_cli)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
