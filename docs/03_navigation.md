# Closed-loop Navigation

[← Back to README](../README.md)

In closed-loop navigation, a VLM agent moves through a 3DGS scene. At every step it sees the rendered views and the goal image, outputs a short sequence of [discrete actions](05_vlm_agent.md#action-space), and the simulator executes them. The workflow has four steps:

| Step | Script | Output |
|---|---|---|
| [1. Generate keypoint pairs](#1-generate-keypoint-pairs) | `scripts/generate_keypoints.py` | Start / goal views and `uid_lst_generated.csv` |
| [2. Run VLM navigation](#2-run-vlm-navigation) | `render_vlm.py`, `render_vlm_batch.py` | Per-case `trajectory.json`, videos and BEV maps |
| [3. Post-hoc pose optimization](#3-post-hoc-pose-optimization) | `pose_opt_batch.py` | Optimized final poses written back to `trajectory.json` |
| [4. Compute evaluation metrics](#4-compute-evaluation-metrics) | `eval/cal_metrics.py`, `eval/cal_metrics_batch.py` | Metric summaries, CSV and LaTeX tables |

The examples below use scene `24_Clark` with the [default data layout](02_dataset.md#directory-layout). Run all commands from the repository root.

## 1. Generate keypoint pairs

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

```text
outputs/24_Clark/cases_random/
├── keypoints/
│   ├── <uid>/{front.jpg, pano.jpg, pose.json}
│   └── ...
├── uid_lst_generated.csv
└── generation_metadata.json
```

> [!TIP]
> If GPU resources are tight or only pose JSONs are required, use `scripts/generate_keypoints_cpu.py` instead.

## 2. Run VLM navigation

Start a VLM backend first (see [Installation](01_installation.md#4-start-a-vlm-backend)).

### 2.1 Single scene (`render_vlm.py`)

Cases are executed one at a time, which is best for prompt debugging or one-off scenes:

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
| `--pose_opt` | Run `PoseOptimizer` at the end of each case (this can also be batched in [step 3](#3-post-hoc-pose-optimization)) |
| `--verification` | Enable the two-stage verify / correct mode (see [VLM agent](05_vlm_agent.md#output-format)) |
| `--no_thought` / `--no_cot` / `--no_principles` / `--no_history` | Ablate the corresponding prompt component |
| `--render_name` | Output sub-directory name (`outputs/<scene>/<results_dir>/<render_name>/...`) |

Each case produces:

```text
outputs/24_Clark/results/qwen3_vl_32b/cases_random/renders_<init_uid>_<goal_uid>/
├── trajectory.json          # per-step positions, actions, similarity, VLM call counts, ...
├── render_log.txt
├── render_trajectory.mp4
├── goal_image.jpg / init_image.jpg
└── map.jpg                  # BEV trajectory map
```

### 2.2 Multi-scene batched (`render_vlm_batch.py`)

Each scene's GS model is loaded only once, cases advance in lock-step, and VLM requests are dispatched concurrently through a `ThreadPoolExecutor`.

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

`--uid_pth` and `--keypoint_path` / `--keypoint_subdir` accept any of: an absolute path, a template containing the `{scene}` placeholder, a relative path under `<scene_model_path>/`, or a top-level CSV file.

## 3. Post-hoc pose optimization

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

For each case, the script writes `goal_distance_opt`, `final_similarity_opt` and the optimized final pose back into `trajectory.json`, and produces `final_opt.jpg` and `render_pose_optimization.mp4`.

## 4. Compute evaluation metrics

### 4.1 Single result directory

```bash
python eval/cal_metrics.py \
    --traj_json_dir outputs/24_Clark/results/qwen3_vl_32b/cases_random
```

The script prints the following, both **before** and **after** pose optimization:

- Average action length, VLM call count and trajectory length.
- Weighted trajectory length (`traj / d_init_goal`).
- SR, OSR and STL (success weighted by trajectory length, reported as SPL in the paper) at 2.5 m and 5.0 m.
- Progress rate (`(d_start − d_end) / traj_length`).
- Mean / min / max final distance to the goal and DINO image similarity.
- A success-rate table bucketed by initial distance.

### 4.2 Multi-scene / multi-model aggregation

```bash
python eval/cal_metrics_batch.py \
    --outputs_root outputs \
    --scenes 24_Clark 28_Garland \
    --models qwen3_vl_32b \
    --keypoints cases_random \
    --batch_summary_csv outputs/aggregate/batch_summary.csv \
    --average_latex_path outputs/aggregate/batch_average.tex
```

It walks `outputs/<scene>/results*/<model>/<keypoint>/` (`--models` filters `<model>`, `--keypoints` filters `<keypoint>`) and writes `*_before_opt` and `*_after_opt` CSVs and LaTeX tables.

## Visualization

- **Keypoints and trajectories**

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

Next: [Diagnostic QA →](04_diagnostic_qa.md)
