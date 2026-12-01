<div align="center">

<h1><i>Lost on Campus</i>: Evaluating Embodied Spatial Reasoning<br>of Vision-Language Models in the Wild</h1>

<b>NeurIPS 2026 · Evaluations &amp; Datasets Track</b>

<br>

<a href="https://neurips.cc/virtual/2026/loc/atlanta/poster/139093"><img alt="Paper" src="https://img.shields.io/badge/Paper-NeurIPS%202026-6f42c1"></a>
<a href="https://arxiv.org/pdf/2611.33145"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.33145-b31b1b?logo=arxiv&logoColor=white"></a>
<a href="https://dyfcalid.github.io/Lost-on-Campus"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-1f6feb?logo=github&logoColor=white"></a>
<a href="https://www.youtube.com/watch?v=VbLLjTL4jtM"><img alt="Video" src="https://img.shields.io/badge/Video-YouTube-ff0000?logo=youtube&logoColor=white"></a>
<a href="https://huggingface.co/datasets/lost-on-campus-project/lost-on-campus"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffcc4d?logo=huggingface&logoColor=white"></a>

[Zehan Zheng](https://dyfcalid.github.io/)<sup>\*</sup>,
[Yanyuan Chen](https://openreview.net/profile?id=~Yanyuan_Chen1)<sup>\*</sup>,
[Deming Li](https://openreview.net/profile?id=~Deming_Li1),
[Yutao Tang](https://openreview.net/profile?id=~Yutao_Tang1),
[Jianwen Xie](https://people.stat.ucla.edu/jxie/),
[Alan Yuille](https://scholar.google.com/citations?user=FJ-huxgAAAAJ&hl=en),
[Jieneng Chen](https://www.jienengchen.com/),
[Cheng Peng](https://cpeng93.github.io/)

Johns Hopkins University &nbsp;·&nbsp; University of Virginia &nbsp;·&nbsp; Stanford University &nbsp;·&nbsp; Lambda

<sup>\*</sup>Equal contribution

</div>

<p align="center">
  <img src="https://dyfcalid.github.io/Lost-on-Campus/assets/framework.png" width="100%" alt="Overview of the Lost on Campus benchmark">
</p>

## ✨ Overview

**Embodied Spatial Reasoning (ESR)** is central to deploying Vision-Language Models (VLMs) in real-world embodied tasks. Yet existing benchmarks mostly test it on static images or in synthetic indoor scenes, where semantic shortcuts often suffice. ***Lost on Campus*** evaluates ESR in **large-scale, real-world outdoor 3D environments** reconstructed with 3D Gaussian Splatting, through a unified reasoning-action framework:

- 🧭 **Closed-loop interactive navigation** (*reasoning in action*): the VLM acts in photorealistic, continuously navigable campus scenes under multimodal spatial instructions.
- 🧩 **Diagnostic QA** (*reasoning in isolation*): 6,000 navigation-grounded questions that probe six fundamental ESR capabilities (action grounding, spatial foresight, metric awareness, goal-directed planning, ego-allocentric localization, and spatio-temporal consistency).

Across 8 open- and closed-source VLMs, outdoor ESR remains far from solved. Models often get close to the goal but fail to stop there, and **spatial foresight** and **ego-allocentric localization** stand out as the main bottlenecks.

<details>
<summary><b>Abstract</b></summary>
<br>

Embodied Spatial Reasoning (ESR) is central to deploying Vision-Language Models (VLMs) in real-world embodied tasks, yet remains inadequately evaluated. Existing benchmarks primarily assess spatial reasoning in static images or synthetic indoor environments, where semantic shortcuts often suffice, making it difficult to faithfully evaluate spatial reasoning capabilities in the wild. In light of this, we present *Lost on Campus*, a benchmark for evaluating ESR in large-scale real-world outdoor 3D environments reconstructed by 3D Gaussian Splatting. Our benchmark introduces a unified reasoning-action evaluation framework that seamlessly integrates diagnostic QA for isolated reasoning with closed-loop interactive navigation for active reasoning under multimodal instructions. To enable fine-grained diagnosis, we evaluate six capability aspects of ESR: action grounding, spatial foresight, metric awareness, goal-directed planning, ego-allocentric localization, and spatio-temporal consistency. Extensive experiments reveal that: (i) Compared to indoor settings, real-world outdoor environments impose substantially higher demands on spatial reasoning, where existing models exhibit poor performance; (ii) VLMs still struggle with fine-grained visual alignment, with failures in spatial foresight and ego-allocentric localization emerging as primary bottlenecks; (iii) Improving multimodal interaction capabilities and long-term spatial reasoning is crucial for advancing embodied intelligence. These findings highlight that faithful evaluation of ESR demands benchmarks tightly coupling perception, reasoning and action within realistic and continuous environments.

</details>

## 🏙️ Benchmark at a Glance

| 🏫 Outdoor 3DGS scenes | 🎞️ Calibrated frames | 📐 Avg. area per scene | 🧠 ESR capabilities | 🧩 Diagnostic QA pairs | 🤖 VLMs evaluated |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **15** | **50K+** | **12.7K m²** | **6** | **6,000** | **8** |

The scenes (11 buildings and 4 road intersections) are captured with Insta360 X4 cameras and centimeter-accurate RTK GPS for metric scale. They are reconstructed with a modified Octree-GS that adds appearance / transient embeddings and triangle primitives and supports collision detection.

## 📊 Main Results

Closed-loop image-goal navigation (general setting, 1,500 cases) and diagnostic QA accuracy averaged over the six capabilities. **Bold**: best, <ins>underline</ins>: second best.

| Model | SR@2.5 ↑ | SR@5 ↑ | OSR@5 ↑ | SPL@5 ↑ | DTG ↓ | QA Avg. ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| ***Proprietary*** | | | | | | |
| Gemini-3-Flash | **25.73** | **49.60** | **67.73** | <ins>31.16</ins> | <ins>10.11</ins> | **63.13** |
| GPT-5-Mini | <ins>11.80</ins> | 30.60 | <ins>49.60</ins> | 24.34 | 13.81 | 53.17 |
| ***Open-source (~30B)*** | | | | | | |
| Qwen3.5-27B | 9.93 | 34.07 | 36.47 | **31.91** | **9.48** | <ins>60.82</ins> |
| Qwen3-VL-32B-Instruct | 6.33 | 28.07 | 32.80 | 24.99 | 11.30 | 51.79 |
| Gemma-4-31B | 10.67 | <ins>36.20</ins> | 40.67 | 28.05 | 11.21 | 60.74 |
| ***Open-source (&lt;10B)*** | | | | | | |
| Qwen3.5-9B | 6.33 | 20.47 | 30.00 | 15.49 | 13.00 | 50.05 |
| Qwen3-VL-8B-Instruct | 10.67 | 25.53 | 39.13 | 20.78 | 13.81 | 44.38 |
| InternVL3.5-8B | 5.33 | 13.73 | 48.60 | 8.08 | 17.12 | 41.54 |

<sub>SR / OSR: success / oracle success rate (%) within 2.5 m or 5 m. SPL: success weighted by path length. DTG: final distance to goal (m). Full navigation, per-capability QA and ablation results are on the <a href="https://dyfcalid.github.io/Lost-on-Campus/#benchmark">project page</a>.</sub>

## 🚀 Getting Started

```bash
git clone https://github.com/dyfcalid/Lost-on-Campus.git && cd Lost-on-Campus
conda env create -f environment.yml && conda activate loc-bench
pip install -r requirements.txt
git clone https://github.com/g-truc/glm.git submodules/diff-surfel-rasterization/third_party/glm
bash install.sh   # builds the rasterizer and simple-knn CUDA extensions
```

Then download the scenes, start a VLM server and run the benchmark by following the guides:

| Guide | Contents |
|---|---|
| 📦 [Installation](docs/01_installation.md) | Environment, CUDA extensions, VLM backends (vLLM / OpenAI / Gemini) |
| 🗺️ [Dataset](docs/02_dataset.md) | Downloading the 15 scenes and QA samples, data layout and path options |
| 🧭 [Closed-loop Navigation](docs/03_navigation.md) | Keypoint sampling → VLM rollout → pose optimization → metrics → visualization |
| 🧩 [Diagnostic QA](docs/04_diagnostic_qa.md) | Evaluating the six ESR sub-tasks on the released samples, and collecting new ones |
| 🤖 [VLM Agent](docs/05_vlm_agent.md) | Agent configuration, prompting, output schema and action space |

## 🗂️ Repository Structure

<details>
<summary>Click to expand</summary>

```text
Lost-on-Campus/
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
│   ├── collect_subtask_*_samples.py # Diagnostic QA sample collection
│   ├── eval_subtask_*_vlm.py        # Diagnostic QA VLM evaluation
│   └── eval_vlm_provider.py         # VLM provider / schema utilities
├── eval/
│   ├── cal_metrics.py           # Metrics for a single result directory
│   └── cal_metrics_batch.py     # Multi-scene / multi-model aggregation
├── docs/                        # Detailed guides (installation, dataset, navigation, QA, agent)
├── render_vlm.py                # Sequential single-case VLM rollout
├── render_vlm_batch.py          # Multi-scene + lock-step batched VLM rollout
├── pose_opt_batch.py            # Post-hoc pose optimization over all saved cases
├── environment.yml              # Conda environment definition
├── requirements.txt             # pip dependencies
└── install.sh                   # Build the two CUDA submodules
```

</details>

## 📝 Citation

If you find *Lost on Campus* useful for your research, please consider giving this repository a ⭐ and citing our paper:

```bibtex
@article{zheng2026lostoncampus,
  title     = {Lost on Campus: Evaluating Embodied Spatial Reasoning of Vision-Language Models in the Wild},
  author    = {Zheng, Zehan and Chen, Yanyuan and Li, Deming and Tang, Yutao and Xie, Jianwen and Yuille, Alan and Chen, Jieneng and Peng, Cheng},
  journal   = {arXiv preprint arXiv:2611.33145},
  year      = {2026}
}
```

## Acknowledgements

This codebase builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and [Octree-GS](https://github.com/city-super/Octree-GS). We thank the authors for open-sourcing their work. The rasterizer in [`submodules/diff-surfel-rasterization`](submodules/diff-surfel-rasterization) is distributed under its original [license](submodules/diff-surfel-rasterization/LICENSE.md).
