[rigtune_amd](../README.md) / [Guides](README.md) / Usage and further reading

# Usage and further reading

- [Quickstart](#quickstart)
- [Learn more](#learn-more)

## Quickstart

```bash
git clone https://github.com/snapetech-org/rigtune_amd.git
cd rigtune_amd
python -m pip install -e .
pip install "vllm==0.33.0"     # ran on driver 595; 0.29.0 needs 580+; older drivers: "vllm==0.11.0" "transformers>=4.56,<5"
rigtune serve Qwen/Qwen2.5-3B-Instruct --workload chat
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-3B-Instruct","messages":[{"role":"user","content":"hi"}]}'
```

The first launch calibrates and caches the result for this machine, model, objective and workload. After that it serves straight away. To tune for your own traffic, pass a sample of it with `--workload-file prompts.jsonl`, one prompt per line. Add `--speculative all` to also try a checkpoint's own MTP head and draft models.

Optional extras:
- **Suffix decoding** needs arctic-inference built for the Python that runs vLLM: `CMAKE_ARGS="-DPython_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')" python -m pip install --no-cache-dir --force-reinstall arctic-inference==0.1.1` ([why each part](../docs/usage.md#suffix-decoding)).
- **SGLang** can live in its own environment: set `SGLANG_PYTHON` to its `python`.
- **llama.cpp** needs `llama-server` built for your runtime. CUDA uses `LLAMA_SERVER_CUDA`, HIP/ROCm uses `LLAMA_SERVER_HIP`, and Vulkan uses `LLAMA_SERVER_VULKAN`; all may fall back to `LLAMA_SERVER` or `PATH`.

AMD discovery and llama.cpp device selection: [docs/amd.md](../docs/amd.md).
The AMD guide also covers ROCm vLLM/SGLang detection, AMD power-cap recovery, and the opt-in junction-temperature calibration guard.

With Docker (NVIDIA, built on the official vLLM image):

```bash
docker build -t rigtune .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.rigtune:/root/.rigtune rigtune serve Qwen/Qwen2.5-3B-Instruct
```

For AMD ROCm, use a host driver compatible with the image, pass through the KFD and DRM devices, and add the
host groups that own them (usually `video` and `render`):

```bash
docker build -f Dockerfile.rocm -t rigtune-amd:rocm .
docker run --rm -it --device=/dev/kfd --device=/dev/dri --ipc=host \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.rigtune:/root/.rigtune \
  rigtune-amd:rocm serve Qwen/Qwen2.5-3B-Instruct --workload chat
```

The ROCm image tag follows AMD's published Radeon vLLM development image. Check [AMD's ROCm vLLM guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/advanced/advancedrad/linux/llm/build-docker-image.html) for current compatible tags.

### Supported hardware

Linux, Python 3.10–3.13.
- **NVIDIA GPUs of compute capability 7.5 or newer** run vLLM, SGLang and llama.cpp. Upstream rigtune measured on an A40, A100, H100 NVL, L4 and RTX 4090.
- **AMD Radeon GPUs** run llama.cpp with a HIP/ROCm or Vulkan build. AMD support is currently tested on the RX 7900 XT with HIP/ROCm; other cards and Vulkan remain hardware-dependent.
- **Older NVIDIA GPUs and x86 CPUs** run llama.cpp.
- **Never benchmarked:** vLLM-CPU and pre-Turing GPUs ([details](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/benchmarks.md#hardware-and-engines-measured)).

Checked with vLLM 0.11.0, 0.29.0 and 0.33.0 and SGLang 0.5.19 and 0.5.23. `rigtune probe` lists them. Any other release gets a warning, not a refusal.

Opt-in calibration and serving controls: [safeguards](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/runtime-hardening.md).

## Learn more

- [docs/benchmarks.md](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/benchmarks.md): every result, at a glance and in full, with methods, ablations, quality, limits and what's still unmeasured.
- [docs/usage.md](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/usage.md): how calibration works, workloads, objectives, every search option and the CLI.
- [docs/writeup.md](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/writeup.md): the design of the memory planner, calibration and the predictor, what the evidence does and doesn't support, and the roadmap.
- [docs/decisions.md](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/decisions.md): why each choice is the way it is, including why not just random search, with the measurement that settled it.
- [benchmarks/strategies/SUMMARY.md](../benchmarks/strategies/SUMMARY.md): every table, regenerated from the raw JSON.
- [CONTRIBUTING.md](../CONTRIBUTING.md): development setup, tests and adding a backend.

MIT licensed.

[All guides](README.md) · [Back to rigtune_amd](../README.md)
