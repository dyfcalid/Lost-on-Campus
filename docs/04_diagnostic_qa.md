# Diagnostic QA

[← Back to README](../README.md)

Diagnostic QA tests six fundamental Embodied Spatial Reasoning (ESR) capabilities one at a time, using multiple-choice questions grounded in navigation. Each capability is a sub-task with a sample **collector** (`scripts/collect_subtask_<sub-task>_samples.py`) and a VLM **evaluator** (`scripts/eval_subtask_<sub-task>_vlm.py`):

| ESR capability | Sub-task | What the VLM is asked |
|---|---|---|
| Action grounding | `action` | Infer the actions executed between consecutive observations |
| Spatial foresight | `prediction` | Pick the observation that results from executing an action sequence |
| Metric awareness | `distance` | Judge how the distance to a goal view changes along a sequence, or which frame is closest / farthest |
| Goal-directed planning | `subgoal` | Choose the intermediate view that lies between a start view and a goal view |
| Ego-allocentric localization | `localization` | Locate itself or the goal on a bird's-eye-view (BEV) map |
| Spatio-temporal consistency | `object` | Tell whether a landmark is still visible and how it moved or where it is relative to the camera |

<p align="center">
  <img src="https://dyfcalid.github.io/Lost-on-Campus/assets/qa_examples.png" width="100%" alt="Diagnostic QA examples for the six ESR capabilities">
</p>

Pre-collected QA samples are provided in `QA.zip` (see [Dataset](02_dataset.md)). To build your own samples, follow the two steps below.

## 1. Collect samples

All collectors except `subgoal` sample short observation windows from existing navigation rollouts (the `trajectory.json` files produced by [closed-loop navigation](03_navigation.md)), so no re-rollout is required. `localization` also uses the reconstruction camera poses, and `subgoal` samples directly from the reconstruction camera poses under `--data_root`. Collectors store only poses and metadata. Images are rendered later by the evaluators.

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

```bash
python scripts/collect_subtask_subgoal_samples.py \
    --data_root data \
    --scenes 24_Clark 28_Garland \
    --output eval/subtask_subgoal_samples.json \
    --total_samples 1000
```

The other collectors are `collect_subtask_{distance,object,localization,prediction}_samples.py`. Each script documents its options in its module docstring and `--help`. The `object` collector also queries a VLM to detect landmarks, so pass `--base_url` and `--model_name` for your server.

## 2. Evaluate a VLM

```bash
python scripts/eval_subtask_action_vlm.py \
    --samples_json eval/subtask_action_samples.json \
    --output_dir outputs_subtask/action \
    --base_url http://localhost:8002/v1 \
    --model_name Qwen/Qwen3-VL-32B-Instruct
```

The matching evaluators are `eval_subtask_{distance,object,localization,prediction,subgoal}_vlm.py`. Each one batches samples by source scene, loads the GS model on demand, renders the required views, queries the VLM, and reports overall and per-scene metrics. To evaluate OpenAI or Gemini models, see [Installation](01_installation.md#openai--gemini).

---

Next: [VLM Agent →](05_vlm_agent.md)
