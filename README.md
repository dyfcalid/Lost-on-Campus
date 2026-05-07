# *Lost on Campus*: Evaluating Embodied Spatial Reasoning of Vision-Language Models in the Wild

It is the codebase for our *Lost on Campus* benchmark, which aims to evaluate ESR of Vision-Language Model (VLM) in large-scale real-world outdoor 3D environments reconstructed by 3D Gaussian Splatting. Our benchmark introduces a unified reasoning-action evaluation framework that seamlessly integrates diagnostic QA for isolated reasoning with closed-loop interactive navigation for active reasoning under multimodal instructions.



## Table of Contents

- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Data and Pretrained Scene Models](#data-and-pretrained-scene-models)
- [End-to-End Workflow](#end-to-end-workflow)
  - [1. Generate Keypoint Pairs](#1-generate-keypoint-pairs)
  - [2. Run VLM Navigation](#2-run-vlm-navigation)
  - [3. Post-hoc Pose Optimization](#3-post-hoc-pose-optimization)
  - [4. Compute Evaluation Metrics](#4-compute-evaluation-metrics)
- [Visualization Tools](#visualization-tools)
- [Sub-task Benchmarks](#sub-task-benchmarks)
- [VLM Configuration and Prompting](#vlm-configuration-and-prompting)
- [Action Space](#action-space)



## Repository Layout

```
GSWM-VLM-dev/
├── arguments/                   # ModelParams / PipelineParams / OptimizationParams
├── gaussian_renderer/           # GS render wrapper
├── scene/                       # GaussianModel, Scene, Camera, COLMAP/dataset readers
├── navigation/
│   ├── vlm.py                   # VLMAgent (vLLM / OpenAI / Gemini)
│   ├── simulation.py            # ActionSimulator: simulate action sequences in the world model
│   ├── pose.py                  # PoseOptimizer: differentiable 3-DoF pose refinement
│   ├── history.py               # HistoryManager (sliding window + grid)
│   ├── similarity.py            # DINO_Similarity (DINO image similarity)
│   └── utils.py                 # cubemap, local axes, IO helpers
├── utils/                       # camera / graphics / loss / eval / visualize utilities
├── submodules/
│   ├── diff-surfel-rasterization/  # 2DGS rasterizer
│   └── simple-knn/                 # KNN acceleration
├── scripts/
│   ├── generate_keypoints.py        # Sample (init, goal) pairs and render goal images
│   ├── generate_keypoints_cpu.py    # Sample poses only (no GPU rendering)
│   ├── visualize_keypoints.py       # Visualize keypoints (init/goal + BEV trajectories)
│   ├── visualize_reconstruction.py  # BEV visualization of the reconstruction trajectory
│   ├── collect_subtask_*_samples.py # Sub-task(Q&A) sample collection
│   ├── eval_subtask_*_vlm.py        # Sub-task(Q&A) VLM evaluation
│   └── eval_vlm_provider.py         # VLM provider / schema utilities
├── eval/
│   ├── cal_metrics.py           # Metrics for a single result directory
│   └── cal_metrics_batch.py     # Multi-scene / multi-model aggregation
├── render_vlm.py                # Sequential single-case VLM rollout
├── render_vlm_batch.py          # Multi-scene + lock-step batched VLM rollout
├── pose_opt_batch.py            # Post-hoc pose optimization over all saved cases
├── environment.yml              # Conda environment definition
├── requirements.txt             # pip dependencies
└── install.sh                   # Build the two CUDA submodules
```


## Installation

### 1. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate loc-bench
```

### 2. Install pip dependencies

```bash
pip install -r requirements.txt
```

### 3. Install GLM dependency

You need to manually install `glm` in the `submodules/diff-surfel-rasterization/third_party` directory. For example, using git clone:

```bash
cd submodules/diff-surfel-rasterization/third_party
git clone https://github.com/g-truc/glm.git
cd ../../../../
```

### 4. Build and install the CUDA submodules

`install.sh` builds the 2DGS rasterizer and the KNN helper:

```bash
bash install.sh
```

which is equivalent to:

```bash
cd submodules/diff-surfel-rasterization && pip install -e .
cd ../simple-knn && pip install -e .
cd ../../
```

### 5. Start a VLM backend (vLLM example)

By default the code talks to a local vLLM server through the OpenAI-compatible protocol, e.g.:

```bash
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-VL-32B-Instruct --host 0.0.0.0 --port 8002 --dtype auto --max-model-len 32768 
```

You can also point at OpenAI / Gemini by passing `--model_name gpt-...` or `--model_name gemini-...`; `VLMAgent` will auto-detect the provider and switch to the corresponding default base URL (or you can override it explicitly via `--base_url`).


## Data and Pretrained Scene Models

Download dataset from [lost-on-campus-project/lost-on-campus · Datasets at Hugging Face](https://huggingface.co/datasets/lost-on-campus-project/lost-on-campus)

The data and GS models are organized as follows (the default layout, overridable via `--data_root` / `--outputs_root`):

```
data/
├── 24_Clark/                  # Source scene data (COLMAP / images / ...)
└── 28_Garland/

outputs/
├── 24_Clark/                  # Trained outputs (cfg_args, point_cloud/, appearance/, ...)
│   ├── cfg_args
│   ├── point_cloud/iteration_*/
│   └── ...
└── 28_Garland/
```

`render_vlm.py` uses `arguments.get_combined_args` to load `outputs/<scene>/cfg_args` and recover the original `ModelParams` / `PipelineParams` used at training time.


---

## End-to-End Workflow

The example below uses scene `24_Clark`. All commands should be run from the repository root.

### 1. Generate Keypoint Pairs

`scripts/generate_keypoints.py` samples (init, goal) view pairs from the training cameras:

- Filters pairs by Euclidean distance into `[min_distance, max_distance]`.
- Optional vertical-distance constraints (`--max_vertical_diff` / `--force_same_height`).
- Optional random horizontal rotation / translation perturbations.
- Optional farthest-pair / distance-stratified sampling.
- Renders and saves `front`, `pano`, and `pose.json` for each keypoint, and writes `uid_lst_generated.csv` (two columns: `init_scene, goal_scene`).

```bash
python scripts/generate_keypoints.py \
    -s data/24_Clark \
    -m outputs/24_Clark \
    --min_distance 5.0 \
    --max_distance 25.0 \
    --random_rotation 360.0 \
    --max_vertical_diff 1.0 \
    --force_same_height \
    --distance_uniform_sampling \
    --distance_bins 20 \
    --num_pairs 100 \
    --output_dir outputs/24_Clark/cases_random
```

Output:

```
outputs/24_Clark/cases_random/
├── keypoints/
│   ├── <uid>/{front.jpg, pano.jpg, pose.json}
│   └── ...
├── uid_lst_generated.csv
└── generation_metadata.json
```

> If GPU resources are tight or only pose JSONs are required, use `scripts/generate_keypoints_cpu.py` instead.

### 2. Run VLM Navigation

#### 2.1 Single-scene (`render_vlm.py`)

Cases are executed one at a time. Best for prompt debugging or one-off scenes:

```bash
python render_vlm.py \
    -s data/24_Clark \
    -m outputs/24_Clark \
    --VLM \
    --pose_opt \
    --max_steps 100 \
    --execute_steps -1 \
    --uid_pth outputs/24_Clark/cases_random/uid_lst_generated.csv \
    --keypoint_path outputs/24_Clark/cases_random/keypoints \
    --render_name qwen3_vl_32b/cases_random \
    --base_url http://localhost:8002/v1 \
    --model_name Qwen/Qwen3-VL-32B-Instruct \
    --results_dir results
```

Key flags:

| Flag | Description |
|---|---|
| `--max_steps` | Maximum number of steps per case |
| `--execute_steps` | Number of actions actually executed per VLM call; `-1` executes the full action list returned by the VLM |
| `--pose_opt` | Run `PoseOptimizer` at the end of each case (you can also batch this in step 3) |
| `--no_thought` / `--no_cot` / `--no_principles` / `--no_history` | Ablate the corresponding prompt component |
| `--render_name` | Output sub-directory name (`outputs/<scene>/<results_dir>/<render_name>/...`) |

Each case produces:

```
outputs/24_Clark/results/qwen3_vl_32b/cases_random/renders_<init_uid>_<goal_uid>/
├── trajectory.json          # per-step positions, actions, similarity, VLM call counts, ...
├── render_log.txt
├── render_trajectory.mp4
├── goal_image.jpg / init_image.jpg
└── map.jpg                  # BEV trajectory map
```

#### 2.2 Multi-scene batched (`render_vlm_batch.py`)

Each scene's GS model is loaded only once, cases advance lock-step, and VLM requests are dispatched concurrently via a `ThreadPoolExecutor`.

```bash
python render_vlm_batch.py \
    --outputs_root outputs \
    --data_root data \
    --scenes 24_Clark 28_Garland 30_Gilman \
    --VLM \
    --batch_size 8 \
    --uid_pth cases_random/uid_lst_generated.csv \
    --keypoint_subdir cases_random/keypoints \
    --render_name qwen3_vl_32b/cases_random \
    --max_steps 100 \
    --base_url http://localhost:8002/v1 \
    --model_name Qwen/Qwen3-VL-32B-Instruct
```

`--uid_pth` and `--keypoint_path / --keypoint_subdir` accept any of: an absolute path, a template containing the `{scene}` placeholder, a relative path under `<scene_model_path>/`, or a top-level CSV file.


### 3. Post-hoc Pose Optimization

Run differentiable pose optimization over every case that already has a `trajectory.json`:

```bash
python pose_opt_batch.py \
    --scenes 24_Clark 28_Garland \
    --outputs_root outputs \
    --data_root data \
    --results_dir results \
    --render_name qwen3_vl_32b/cases_random \
    --max_iterations 500 \
    --max_distance 10.0
```

For each case, the script writes back `goal_distance_opt`, `final_similarity_opt` (and the optimized final pose) into `trajectory.json`, and produces `final_opt.jpg` and `render_pose_optimization.mp4`.

### 4. Compute Evaluation Metrics

#### 4.1 Single-directory metrics

```bash
python eval/cal_metrics.py \
    --traj_json_dir outputs/24_Clark/results/qwen3_vl_32b/cases_random
```

The script prints (both **before** and **after** pose-opt):

- Average action length, VLM call count, trajectory length.
- Weighted trajectory length (`traj / d_init_goal`).
- STL @ 2.5m / 5.0m, OSR @ 2.5m / 5.0m.
- Progress Rate (`(d_start − d_end) / traj_length`).
- Mean / min / max final distance to goal and DINO image similarity.
- A success-rate table bucketed by initial distance.

#### 4.2 Multi-scene / multi-model aggregation

```bash
python eval/cal_metrics_batch.py \
    --outputs_root outputs \
    --scenes 24_Clark 28_Garland \
    --models qwen3_vl_32b/cases_random \
    --batch_summary_csv outputs/aggregate/batch_summary.csv \
    --average_latex_path outputs/aggregate/batch_average.tex
```

It walks `outputs/<scene>/results*/<model>/<keypoint>/`, then writes `*_before_opt` and `*_after_opt` CSVs and LaTeX tables.

---

## Visualization Tools

- **Keypoints + trajectories**

  ```bash
  python scripts/visualize_keypoints.py \
      -s data/24_Clark -m outputs/24_Clark \
      --keypoints_dir outputs/24_Clark/cases_random/keypoints \
      --csv_path outputs/24_Clark/cases_random/uid_lst_generated.csv \
      --num_samples 5 --output vis_keypoints.jpg
  ```

- **Reconstruction camera trajectory (BEV)**

  ```bash
  python scripts/visualize_reconstruction.py \
      -m outputs/24_Clark -s data/24_Clark \
      --iteration 40000 --split train \
      --up_axis auto --heading_stride 32 --heading_consecutive 4 \
      --plot_mask --output outputs/24_Clark/reconstruction_bev.jpg
  ```

---

## Sub-task Benchmarks (QA)

Sub-task evaluations sample short consecutive observation subsequences from existing rollouts to construct single-step reasoning samples (no re-rollout is required). The flow is two-step:

### 1. Collect samples

```bash
python scripts/collect_subtask_action_samples.py \
    --results_root outputs \
    --scenes 24_Clark 28_Garland \
    --results_dir results \
    --models qwen3_vl_32b \
    --cases cases_random \
    --output eval/subtask_action_samples.json \
    --min_frames 2 --max_frames 5 --total_samples 1000
```

Other sub-tasks have analogous scripts: `collect_subtask_distance_samples.py`, `collect_subtask_object_samples.py`, `collect_subtask_localization_samples.py`, `collect_subtask_prediction_samples.py`, `collect_subtask_subgoal_samples.py`.

### 2. Evaluate the VLM on the samples

```bash
python scripts/eval_subtask_action_vlm.py \
    --samples_json eval/subtask_action_samples.json \
    --output_dir outputs_subtask/action \
    --base_url http://localhost:8002/v1 \
    --model_name Qwen/Qwen3-VL-32B-Instruct
```

The matching evaluators are `eval_subtask_{distance,object,localization,prediction,subgoal}_vlm.py`. Each one batches samples by source scene, loads the GS model on demand, renders the required views, queries the VLM, and reports overall and per-scene metrics.

---

## VLM Configuration and Prompting

`render_vlm*.py` instantiates `VLMAgent` from a `vlm_config` dictionary. The most important fields are:

```python
vlm_config = {
    'api_key': 'xxxx',
    'base_url': 'http://localhost:8002/v1',
    'model_name': 'Qwen/Qwen3-VL-32B-Instruct',
    'temperature': None,

    'history_length': 100,           # Cap on retained history steps
    'msg_multi_turn': 1,             # Multi-turn messages kept in the prompt
    'use_guided_decoding': True,     # vLLM regex-guided decoding
    'use_similarity': False,         # Insert similarity hints into the prompt
    'use_stitch_image': False,       # Stitch multi-view images into a single image
    'use_annotate_image': True,      # Add a label bar at the top of each view

    'system_prompt_config': {
        'use_principles': True,      # Include the Core Principles section
        'use_thought': True,         # Output a Thought field
        'use_cot': True,             # Enforce a 5-step structured CoT
        'use_history': True,         # Include action history + grid
        'use_grid': True,            # Include the Navigation History Grid
        'use_verification': False,   # Enable the two-stage verify / correct mode
    },
    'observation_config': {
        'include_front_view': True,
        'include_left_view':  True,
        'include_right_view': True,
        'include_pano':       False,
        'include_back_view':  False,
        'include_up_view':    False,
        'include_down_view':  False,
        'include_depth':      False,
    },
}
```

The VLM is required to produce output that strictly matches one of the following schemas (selected by the prompt configuration):

```text
{"Thought": "1. Goal Analysis ...", "Action": ["W", "Q", "W"]}      # strict CoT
{"Thought": "...",                  "Action": ["W", ...]}           # free-form thought
{"Action": ["W", ...]}                                              # no thought
```

When verification is enabled, the second-stage call additionally outputs:

```text
{"Thought": "...", "Decision": "APPROVE|CORRECT", "Action": ["W", ...]}
```

---

## Action Space

The agent has 7 discrete actions:

| Letter | Meaning |
|---|---|
| `W` | Move forward (default 1m, subject to collision check) |
| `S` | Move backward |
| `A` | Turn left (default 45°) |
| `D` | Turn right (default 45°) |
| `Q` | Turn left (default 15°) |
| `E` | Turn right (default 15°) |
| `X` | Stop / terminate the episode |

Each VLM call returns at most 5 actions (enforced by the `GUIDED_*_REGEX` patterns). Before execution, a depth-based collision predictor (`determine_collision`) may downgrade an action to a no-op and log the event.

---
