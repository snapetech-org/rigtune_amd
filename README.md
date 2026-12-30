# rigtune_amd

Measure local model serving options on your own GPU. This fork adds AMD device discovery and llama.cpp backends for HIP/ROCm and Vulkan.

> The published NVIDIA examples come from upstream. AMD validation is separate. Check the backend and card for each measurement before comparing results.

[AMD guide](docs/amd.md) · [Quickstart](guides/usage-and-further-reading.md#quickstart) · [Benchmarks](docs/benchmarks.md) · [Runtime settings](docs/runtime-hardening.md) · [Contribute](CONTRIBUTING.md) · [All guides](guides/README.md)

## Start with a representative workload

Choose a model that fits the card and a few prompts that resemble your actual workload. Record model revision, context length, driver, backend and available memory. Keep these inputs fixed when comparing runs. If a benchmark fails to load the model, check memory headroom before changing several flags together.

| Task | Reference |
| --- | --- |
| Choose HIP, ROCm or Vulkan | [AMD setup](docs/amd.md) |
| Run the first benchmark | [Quickstart](guides/usage-and-further-reading.md#quickstart) and [usage](docs/usage.md) |
| Make the result reproducible | [GPU session](docs/gpu-session.md) and [benchmark notes](docs/benchmarks.md) |
| Review a serving configuration | [Runtime hardening](docs/runtime-hardening.md) |
| Compare with earlier work | [Upstream measurements](guides/benchmark-interpretation.md#earlier-results-on-llama-31-8b) and [design decisions](docs/decisions.md) |

## Compare results

Look at time to first token, sustained generation and memory pressure for the prompts you care about. Test the selected configuration with a longer request before using it as the default. Keep prompts free of private data if you intend to share the run.

## Project history

This is the [SnapeTech fork](https://github.com/snapetech-org/rigtune_amd) of [rigtune](https://github.com/Aagam-Bothara/rigtune). The original project was named PolyServe. See [profile compatibility](docs/usage.md#renamed-from-polyserve) for older installations.

## Guides

<a id="earlier-results-on-llama-31-8b"></a><a id="how-is-this-different-from-auto_tune-llm-optimizer-and-aiconfigurator"></a>

**[Benchmark interpretation](guides/benchmark-interpretation.md)**

<a id="learn-more"></a><a id="quickstart"></a><a id="supported-hardware"></a>

**[Usage and further reading](guides/usage-and-further-reading.md)**

[Changelog](CHANGELOG.md) · [Report a security issue](SECURITY.md) · [Contribute](CONTRIBUTING.md) · [License](LICENSE) · [Issues](https://github.com/snapetech-org/rigtune_amd/issues)
