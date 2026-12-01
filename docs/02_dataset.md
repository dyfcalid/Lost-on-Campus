# Dataset

[← Back to README](../README.md)

The benchmark data is hosted on 🤗 [Hugging Face](https://huggingface.co/datasets/lost-on-campus-project/lost-on-campus) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license (about 18.2 GB in total). It contains the **15 reconstructed 3DGS campus scenes** used as simulation environments, one self-contained archive per scene, and the **diagnostic QA samples** in `QA.zip`.

| File | Scene type | Registered views | Size |
|:---|:---|---:|---:|
| `24_Clark.zip` | Building | 752 | 0.92 GB |
| `28_Garland.zip` | Building | 836 | 0.78 GB |
| `30_Gilman.zip` | Building | 1,672 | 1.51 GB |
| `34_Hackerman.zip` | Building | 856 | 0.94 GB |
| `35_Hodson.zip` | Building | 860 | 0.83 GB |
| `48_Latrobe.zip` | Building | 1,580 | 1.08 GB |
| `49_Levering.zip` | Building | 960 | 0.88 GB |
| `53_Maryland.zip` | Building | 716 | 0.83 GB |
| `54_Mason.zip` | Building | 1,464 | 0.94 GB |
| `77_Shaffer.zip` | Building | 684 | 0.98 GB |
| `78_Shriver.zip` | Building | 684 | 0.68 GB |
| `Intersection_25_29_36.zip` | Intersection | 804 | 1.44 GB |
| `Intersection_29_36_49.zip` | Intersection | 876 | 2.45 GB |
| `Intersection_53_47_10.zip` | Intersection | 956 | 2.64 GB |
| `Intersection_87.zip` | Intersection | 685 | 1.31 GB |
| `QA.zip` | Diagnostic QA | 6 × 1,000 samples | 3.7 MB |

Each scene archive holds the COLMAP model of the capture in metric scale and the trained 3DGS scene. Faces and license plates were blurred in all captures before reconstruction.

## Download

```bash
pip install -U huggingface_hub

# Everything (~18.2 GB)
hf download lost-on-campus-project/lost-on-campus --repo-type dataset --local-dir downloads

# Or only selected scenes and the QA samples
hf download lost-on-campus-project/lost-on-campus 24_Clark.zip 28_Garland.zip QA.zip \
    --repo-type dataset --local-dir downloads
```

## Unpack

From the repository root, move every downloaded scene into the default layout and extract the QA samples:

```bash
mkdir -p data outputs
for f in downloads/*.zip; do
    s=$(basename "$f" .zip)
    [ "$s" = "QA" ] && continue
    unzip -q "$f" -d downloads
    mv "downloads/$s/data"    "data/$s"
    mv "downloads/$s/outputs" "outputs/$s"
    rmdir "downloads/$s"
done
unzip -q downloads/QA.zip -d .    # -> QA/subtask_*_samples.json
```

## Directory layout

```text
data/<scene>/                          # source path (-s / --data_root)
└── sparse/0/                          # COLMAP model, metric scale (RTK-GPS aligned)
    ├── cameras.bin                    # PINHOLE intrinsics (120° perspective views)
    ├── images.bin                     # poses of the registered views
    ├── points3D.bin                   # sparse SfM point cloud
    └── points3D.ply                   # the same points as PLY (read by the scene loader)

outputs/<scene>/                       # model path (-m / --outputs_root)
├── cfg_args                           # training configuration, restored by the scripts
├── cameras.json                       # training cameras in 3DGS JSON format
└── point_cloud/iteration_40000/
    ├── point_cloud.ply                # LOD anchors with offsets and features
    ├── color_mlp.pt                   # TorchScript decoders for color, geometry,
    ├── geovalue_mlp.pt                #   triangle vertices and sky
    ├── verticesAB_mlp.pt
    ├── sky_mlp.pt
    ├── embedding_appearance.pt        # per-view appearance embeddings (TorchScript)
    └── sky_feature_map.pth            # sky feature map

QA/
└── subtask_<sub-task>_samples.json    # diagnostic QA samples (see Diagnostic QA)
```

Keypoints and rollout results produced by the navigation scripts are also written under `outputs/<scene>/` (see [Closed-loop Navigation](03_navigation.md)).

## Path options

| Scripts | How scenes are located |
|:---|:---|
| Single-scene, e.g. `render_vlm.py`, `scripts/generate_keypoints.py` | `-s data/<scene>` (source) and `-m outputs/<scene>` (model) |
| Multi-scene: `render_vlm_batch.py`, `pose_opt_batch.py` | `--data_root` / `--outputs_root` (defaults `data` / `outputs`), with scene names from `--scenes` |
| Diagnostic QA evaluators: `scripts/eval_subtask_*_vlm.py` | The model path stored in each sample (`outputs/<scene>`) and source data from `--data_root` (default `data`) |

The rendering scripts call `arguments.get_combined_args` to load `outputs/<scene>/cfg_args` and recover the `ModelParams` / `PipelineParams` used at training time. Because the QA samples store relative model paths, run the evaluators from the repository root.

---

Next: [Closed-loop Navigation →](03_navigation.md)
