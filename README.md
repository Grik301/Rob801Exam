# ROB801 Assignment 4

This repository is the exam solution for the Advanced Motion Planning Course. It is based on Assignment 4 and keeps the original Assignment 4 POMDP manipulation tasks as reference material (https://github.com/Grik301/Rob801Assignment4.git).

This project keeps two original POMDP manipulation tasks and adds one exam stacking task in MuJoCo with a Franka Panda arm:

- Exam stacking task: stack three cubes with POMCP/MCTS and Q-learning
- Policies: baseline, tabular Q-learning, and POMCP/MCTS for stacking
- Modes: train, run one episode, evaluate tasks

The original Assignment 4 command-line entry point is `pomdp_mujoco.py`. The stacking exam scripts are `pomcp_stacking.py` and `q_stacking.py`.

## Project Files

- `pomdp_mujoco.py`: command-line interface
- `pomdp.py`: task definitions, belief update, training, evaluation, logging
- `mujoco_scene.py`: builds the runtime MuJoCo scene
- `mujoco_ik.py`: inverse kinematics and waypoint planning
- `mujoco_replay.py`: executes high-level actions in simulation
- `mujoco_common.py`: shared constants, scene dataclasses, object colors
- `pomcp_stacking.py`: cube stacking with POMCP/MCTS, noisy observations, MuJoCo replay, and video export
- `q_stacking.py`: cube stacking Q-learning baseline using the same stacking environment and controller
- `POMCT/`: POMCP implementation used by the stacking planner

## Setup

Activate the environment first, then use plain `python` commands:

```bash
git clone https://github.com/Grik301/Rob801exam.git
cd Rob801Exam
conda create --name simtoreal python=3.11
conda activate simtoreal
pip install -r requirements.txt
```

## Stacking Exam Task

The stacking task uses the same Franka controller and pick-place motion primitives as the original tasks. The goal sequence is:

```text
obj1 -> stack base, obj2 -> obj1, obj3 -> obj2
```

The symbolic observation space has a small default noise rate of `0.05`. When noise is sampled, the observation becomes `noisy:ambiguous_stack_sensor`; rewards and physical state transitions are unchanged.

Run POMCP/MCTS for stacking:

```bash
python pomcp_stacking.py run --seed 0 --output-dir results
python pomcp_stacking.py evaluate --episodes 5 --output-dir results
```

Run the Q-learning baseline for stacking:

```bash
python q_stacking.py train --train-episodes 2000 --output-dir results --retrain
python q_stacking.py run --seed 0 --output-dir results
python q_stacking.py evaluate --test-episodes 5 --output-dir results
```

The observation noise can be changed with `--observation-noise`:

```bash
python pomcp_stacking.py run --seed 0 --observation-noise 0.02
python q_stacking.py evaluate --test-episodes 5 --observation-noise 0.02
```

## Show The Simulation

Show the stacking task:

```bash
python pomcp_stacking.py run --seed 0 --simulate --mujoco-gl glfw
python q_stacking.py run --seed 0 --simulate --mujoco-gl glfw
```

`--simulate` opens the viewer. `--mujoco-gl glfw` is the correct backend for a normal Linux desktop session.

## Save MP4 Videos

```bash
python pomcp_stacking.py run --seed 0 --output-dir results --video-output results/stacking_pomcp_seed0.mp4
python q_stacking.py run --seed 0 --output-dir results --video-output results/stacking_qlearning_seed0.mp4
```

Important:

- `--video-output` does not open the live viewer in the same run.
- Video export requires OpenCV (`cv2`) in the active environment.
- The `results/` directory is created automatically when needed.

## Saved Results

The `evaluate` command writes:

- `results/trial_records.csv`
- `results/summary_results.csv`
- `results/summary_results.txt`
- Q-table and training-history files for each task

The stacking evaluations write:

- `results/stacking_pomcp_trials.csv`
- `results/stacking_pomcp_summary.txt`
- `results/stacking_qlearning_trials.csv`
- `results/stacking_qlearning_summary.txt`
- `results/stacking_q_table.json`
