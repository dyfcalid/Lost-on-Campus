# Dataset

[← Back to README](../README.md)

The benchmark data is hosted on 🤗 [Hugging Face](https://huggingface.co/datasets/lost-on-campus-project/lost-on-campus) under the CC BY 4.0 license. It contains **15 outdoor scenes** (11 building-level and 4 intersection-level), one archive per scene (about 1.8–4.5 GB each, about 45 GB in total), plus the diagnostic QA samples in `QA.zip`.

| Type | Scenes |
|---|---|
| Building | `24_Clark` `28_Garland` `30_Gilman` `34_Hackerman` `35_Hodson` `48_Latrobe` `49_Levering` `53_Maryland` `54_Mason` `77_Shaffer` `78_Shriver` |
| Intersection | `Intersection_25_29_36` `Intersection_29_36_49` `Intersection_53_47_10` `Intersection_87` |

## Download

```bash
pip install -U huggingface_hub

# Everything (~45 GB)
hf download lost-on-campus-project/lost-on-campus --repo-type dataset --local-dir downloads

# Or only selected scenes and the QA samples
hf download lost-on-campus-project/lost-on-campus 24_Clark.zip 28_Garland.zip QA.zip \
    --repo-type dataset --local-dir downloads
```

## Directory layout

Each scene archive contains the source captures (`data/`: images and the COLMAP model in `sparse/0`) and the trained 3DGS scene model (`outputs/`). The scripts look for them under two roots, `data/<scene>` and `outputs/<scene>` by default. You can point elsewhere with `-s` / `-m` for single-scene scripts, or `--data_root` / `--outputs_root` for the batch scripts.

```text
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

For example, to unpack `24_Clark` into this layout:

```bash
unzip -q downloads/24_Clark.zip -d downloads
mkdir -p data outputs
mv downloads/24_Clark/data    data/24_Clark
mv downloads/24_Clark/outputs outputs/24_Clark
```

The rendering scripts call `arguments.get_combined_args` to load `outputs/<scene>/cfg_args` and recover the `ModelParams` / `PipelineParams` used at training time.

---

Next: [Closed-loop Navigation →](03_navigation.md)
