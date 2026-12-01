# Installation

[← Back to README](../README.md)

The reference environment in [`environment.yml`](../environment.yml) uses **Python 3.11** and **PyTorch 2.10** built for **CUDA 12.8** (pip wheels from `download.pytorch.org`). A CUDA-capable GPU is required to render the 3DGS scenes, and a CUDA 12.x toolkit (`nvcc` on `PATH` or `CUDA_HOME` set) is required to build the rasterizer.

## 1. Clone the repository

```bash
git clone https://github.com/dyfcalid/Lost-on-Campus.git
cd Lost-on-Campus
```

## 2. Create the environment

```bash
conda env create -f environment.yml
conda activate loc-bench
pip install -r requirements.txt
```

## 3. Build the CUDA extensions

The rasterizer depends on [GLM](https://github.com/g-truc/glm), which is not shipped with this repository. Clone it into the rasterizer's `third_party/` folder:

```bash
git clone https://github.com/g-truc/glm.git submodules/diff-surfel-rasterization/third_party/glm
```

Then build and install the 2DGS rasterizer and the KNN helper:

```bash
bash install.sh
```

which is equivalent to:

```bash
pip install --no-build-isolation submodules/diff-surfel-rasterization
pip install --no-build-isolation submodules/simple-knn
```

## 4. Start a VLM backend

### vLLM (default)

By default the agent talks to a local [vLLM](https://github.com/vllm-project/vllm) server through the OpenAI-compatible API. vLLM is not part of `requirements.txt`; install it separately (e.g. in its own environment), then launch a server:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-VL-32B-Instruct \
    --host 0.0.0.0 --port 8002 \
    --dtype auto --max-model-len 32768
```

### OpenAI / Gemini

The provider is inferred from `--model_name`: `gpt-*` and `o1` / `o3` / `o4` models use OpenAI, names containing `gemini` use Gemini, and everything else is treated as a vLLM model. If `--base_url` / `--api_key` are omitted, the provider's default endpoint is used and the key is read from `OPENAI_API_KEY`, or `GEMINI_API_KEY` / `GOOGLE_API_KEY`:

```bash
export OPENAI_API_KEY=<your-key>
python render_vlm.py ... --model_name gpt-5-mini
```

This applies to the navigation scripts (`render_vlm.py`, `render_vlm_batch.py`) and the diagnostic QA evaluators (`scripts/eval_subtask_*_vlm.py`). The evaluators also accept `--provider {vllm,openai,gemini}` to override the detected provider.

> [!NOTE]
> Without `--base_url`, vLLM requests go to `http://localhost:8002/v1` in the navigation scripts but to `http://localhost:8010/v1` in the diagnostic QA scripts, so pass `--base_url` to match your server. The `object` QA collector always uses its `--base_url` / `--api_key` exactly as given.

---

Next: [Dataset →](02_dataset.md)
