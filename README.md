# Edge LLM Inference Benchmark: LFM2.5-1.2B on a 2021 Consumer Laptop

> **Measured, not estimated.** I began this investigation by testing whether a 1.2B language model could reach 40–70 tokens/s on my 2021 Intel i5-1135G7 laptop with Iris Xe graphics. I wanted to establish what useful local inference could achieve on existing consumer hardware, rather than assume that an expensive discrete GPU was a prerequisite. The investigation is now developing into a reproducible edge-AI performance study: hardware, runtime, model, memory, latency and workload evidence are kept together so deployment decisions can be examined and defended.

[![Study protocol](https://img.shields.io/badge/method-study%20protocol-blue)](docs/STUDY_PROTOCOL.md)
[![Evidence schema](https://img.shields.io/badge/data-JSON%20Schema-green)](schemas/benchmark-result.schema.json)

## Why this repository exists

I started with a specific, unverified performance claim: “LFM2.5-1.2B runs at 40–70 tokens per second on an Intel i5-1135G7 with Iris Xe via Vulkan, out of the box.” Public LLM performance claims often feature dedicated GPUs or high-end CPUs with substantially more memory. I wanted to test a more constrained and reproducible case using hardware I already had: a 2021 consumer laptop with 8 GB of RAM.

In the original experiment, I observed that the CPU path outperformed the tested integrated-GPU path for this model and software stack. That was a useful result because it challenged the assumption that the available integrated GPU would necessarily be the fastest local inference route. It is not, however, evidence that CPUs are universally faster than GPUs. The study now separates those historical observations from repeatable measurements and asks a broader deployment question:

**Which compute provider is suitable for a particular edge workload, under explicit latency, memory, quality, reliability, energy and cost constraints?**

### My research contribution and motivation

My contribution is to investigate, measure and document the practical limits of running useful AI workloads on modest, already-owned consumer hardware. I am building on an initial single-device experiment by developing a repeatable protocol, machine-readable result records, validation and analysis tools, and a framework for making workload-specific compute-placement decisions.

The motivation is both technical and practical. If a capable model can run locally on hardware that people and small organisations already own, some use cases may be accessible without first purchasing a discrete GPU or relying on a continuously available cloud service. That possibility is relevant to cost, access, offline use and digital inclusion. It is a research motivation, not a demonstrated social or environmental outcome: this benchmark does not yet measure energy per task, hardware lifecycle impact, or learning outcomes.

## Research evolution

```mermaid
flowchart TD
  A[Original claim: 40–70 tok/s on Iris Xe] --> B[Single-device investigation]
  B --> C[Historical CPU / iGPU / runtime measurements]
  C --> D[Repeatable benchmark harness]
  D --> E[Machine-readable evidence and protocol]
  E --> F[Run-level statistics and visual analysis]
  F --> G[Workload-specific AKCloud provider decisions]
  G --> H[New hardware, runtimes and workloads]
  H --> D
```

I am retaining the original VivoBook investigation as the starting point. The wider study extends that work; it does not replace or retrospectively rewrite the original findings.

## Current study status

| Capability | Status | Evidence boundary |
|---|---|---|
| Original VivoBook investigation | Historical baseline | Results retained below; not all runs have raw machine-readable captures |
| OpenVINO repeated-run harness | Present on `main` | Workflow and runner paths exist; actual target-machine runs are still required |
| GitHub-hosted CPU reference | Workflow path added | Hosted runner hardware is variable and must be recorded per run |
| VivoBook self-hosted runner | Optional workflow path | Requires explicit runner registration and a real run |
| Study protocol and evidence classes | Documented | See [study protocol](docs/STUDY_PROTOCOL.md) |
| Machine-readable result schema | Added | See [JSON Schema](schemas/benchmark-result.schema.json) |
| Visual analysis | Script added | Plots are generated only from supplied result JSON; no fabricated sample data |
| AKCloud provider decision framework | Documented | Not a provider ranking; missing dimensions remain unmeasured |

Do not interpret a workflow file or a draft pull request as proof that a benchmark has run. A result is considered measured only when its raw output, machine/runtime metadata and run conditions are retained.

## Original hardware under test

| Component | Specification |
|---|---|
| Laptop | ASUS VivoBook (2021) |
| CPU | Intel Core i5-1135G7, 4 cores / 8 threads, Tiger Lake, 2.4 GHz base |
| GPU | Intel Iris Xe Graphics, 80 EUs, integrated shared memory |
| RAM | 8 GB DDR4 (7.89 GB usable) |
| OS | Windows 10 Home 19045 (22H2) |
| Vulkan | 1.2.198, Intel proprietary driver 30.0.101.1404, conformance 1.2.6.1 |

These are the original experiment's recorded specifications. Every future run must capture its own host, OS, driver, runtime and device metadata rather than inheriting this table.

## Model

**LiquidAI LFM2.5-1.2B-Instruct** is a hybrid architecture combining short-range convolutions and attention, with approximately 1.2B parameters.

Original model variants used:

- Q8_0 (1.19 GB), via Ollama imported from GGUF.
- Q4_0 / QAD (0.66 GB), via Ollama imported from GGUF.
- INT4 group-quantized (0.64 GB), via the pre-converted OpenVINO export `OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov`, group size 128, NNCF, INT4_SYM.

These formats and runtimes are not interchangeable. In particular, Ollama Q4_0/QAD and OpenVINO INT4 group quantization must not be presented as identical implementations of quantization.

## Original results: historical reference set

**Evidence label: historical baseline, not newly re-run.**

The table below preserves the original README measurements. The historical protocol did not provide a complete set of repeated per-run records, so these values are context and hypothesis-generators, not a statistically aligned benchmark dataset.

### Decode throughput

![Original throughput comparison](figures/fig1_throughput.png)

| Runtime | Quantization | Device | tok/s | Prompt eval (tok/s) |
|---|---|---|---:|---:|
| Ollama 0.40.13 | Q8_0 | CPU (AVX2) | 28.0 | 118.5 |
| Ollama 0.40.13 | Q8_0 | GPU (Vulkan) | 14.5 | 99.2 |
| Ollama 0.40.13 | Q4_0 (QAD) | CPU (AVX2) | 38.3 | 121.5 |
| OpenVINO 2026.4.1 | INT4 (group quantized) | CPU (8 threads) | **40.96** | — |
| OpenVINO 2026.4.1 | INT4 (group quantized) | Iris Xe iGPU | 15.28 | — |

### OpenVINO thread scaling

| Threads | tok/s |
|---|---:|
| 4 (physical cores) | 34.96 |
| 8 (all logical threads) | 40.85 |
| Default (automatic) | 40.96 |

### Original RAM observations

![Original RAM and browser-tab budget](figures/fig2_ram_tabs.png)

| Item | Size |
|---|---:|
| Total RAM | 7.89 GB |
| Windows 10 + OS | ~3.5 GB |
| Model (OpenVINO INT4) | 0.64 GB |
| OpenCode / services | ~0.6 GB |
| Free (available) | ~2.23 GB |

The original notes estimated ~14 light Firefox tabs, ~9 medium or ~4 heavy tabs with Chrome closed. These are contextual observations, not a standardised memory benchmark.

### Original interpretation

1. CPU inference outperformed the tested Iris Xe path for this specific model and software stack.
2. The 40 tok/s threshold was reached by the OpenVINO INT4 CPU run; Ollama Q4 CPU was close at 38.3 tok/s.
3. The historical Q4/Q8 comparison suggested a throughput advantage for the smaller quantized model, but it compares different runtime/model paths and should not be treated as a controlled precision experiment.
4. Local conversion through `optimum-cli export openvino` reportedly crashed with access violation 0xC0000005. The pre-converted export was the workable path in that investigation.
5. Tiger Lake has no dedicated NPU. An NPU-targeted model running on CPU is not evidence of NPU acceleration.

The old explanation that shared-memory transfer overhead caused the iGPU result is a plausible hypothesis, not a measured causal finding. The new study should measure memory bandwidth, plugin behaviour and device utilisation before asserting causation.

## New evidence architecture

```mermaid
flowchart TD
  A[Workload definition] --> B[Protocol + pinned configuration]
  B --> C[Model artefact + immutable revision]
  C --> D[Benchmark runner]
  D --> E[Raw JSON + per-run CSV]
  E --> F[Schema validation]
  F --> G[Statistics + uncertainty]
  G --> H[Visual report]
  H --> I[Evidence review]
  I --> J[AKCloud placement decision]
  I --> K[Next experiment]
```

- [Study protocol and statistical rules](docs/STUDY_PROTOCOL.md)
- [Architecture and maturity roadmap](docs/ARCHITECTURE.md)
- [AKCloud compute-provider decision framework](docs/AKCLOUD_DECISION_FRAMEWORK.md)
- [Benchmark result JSON Schema](schemas/benchmark-result.schema.json)
- [Historical values in CSV form](data/historical-reference.csv)

## New ways to visualise findings

The study is moving beyond a single throughput bar chart. Its analysis script creates:

1. **Run-level throughput distributions**: exposes variation and outliers rather than hiding them behind a mean.
2. **Throughput vs process-memory scatter**: helps identify speed/memory trade-offs. It uses recorded post-run process RSS when peak RSS is unavailable. RSS is explicitly not total system or accelerator memory.
3. **Machine-readable summary**: n, mean, median, standard deviation and coefficient of variation (CV).

When latency, energy, quality and cost measurements are added, these should become additional views rather than being inferred from throughput.

### Generate the views

Install the analysis and validation dependencies:

```bash
python -m pip install matplotlib jsonschema
```

After downloading one or more benchmark result JSON files into a local folder:

```bash
python analysis/visualize_results.py results/benchmark-a.json results/benchmark-b.json --out figures/generated
```

Validate downloaded benchmark JSON against the published schema with `python analysis/validate_results.py results/benchmark-a.json results/benchmark-b.json`. The visualiser does not manufacture example results. If no valid result files are supplied, it fails rather than drawing a misleading chart. Generated plots are local outputs until deliberately reviewed and committed.

## Reproducibility and fair comparison

A hardware comparison is valid only when the same model artefact/revision, prompt, output budget, runtime family/version and device class are used. CPU-vs-CPU is the first baseline. An iGPU run is a separate device experiment and must record its driver and plugin.

A precision comparison requires validated exports of the same model and architecture, plus a quality/task evaluation. The harness benchmarks a model in the precision in which it is published; it does not automatically convert FP16 to INT8 or INT4. It uses OpenVINO GenAI's own generated-token, TTFT and TPOT telemetry when available, and keeps runtime throughput distinct from end-to-end wall-clock throughput.

For every run, preserve:
- immutable model revision and configuration;
- host CPU, logical/physical core information, RAM, OS, driver and power mode;
- runtime, Python and dependency versions;
- device/plugin and thread settings;
- prompt identity, prompt token count and output-token target;
- warm-up policy, every measured repetition and failures;
- model load time, latency, throughput and memory metrics;
- commit SHA and raw output.

See [STUDY_PROTOCOL.md](docs/STUDY_PROTOCOL.md) for the full procedure and evidence classification.

## Running the OpenVINO cross-hardware workflow

The workflow in `.github/workflows/openvino-precision-benchmark.yml` provides two execution paths. Its default model is the standard `OpenVINO/LFM2.5-1.2B-Instruct-int4-ov` export, whose model card demonstrates CPU inference. The historical group-quantized `int4-gq-ov` export is a separate artefact marketed for Intel NPU use; do not assume it will execute on this i5-1135G7 or treat its results as the same model package.

- GitHub-hosted Ubuntu x64 CPU reference.
- Optional VivoBook Windows self-hosted runner, explicitly enabled by a manual workflow input.

See [cross-hardware benchmark instructions](docs/cross-hardware-benchmarks.md) and the step-by-step [Windows VivoBook self-hosted runner setup](docs/VIVOBOOK_SELF_HOSTED_RUNNER.md). The VivoBook runner must be registered with labels `self-hosted`, `Windows`, `X64` and `vivobook-i5-1135g7`. For safety, the workflow only schedules that runner when manually dispatched from `main`. Do not expose a self-hosted runner to untrusted pull-request code. A workflow definition is not a completed benchmark; only retained run artefacts count as evidence.

## What this means for AKCloud

I am not trying to crown a CPU, GPU or NPU as the universal winner. The aim is to produce a workload-to-provider decision with explicit evidence and confidence.

| AKCloud workload | What matters most |
|---|---|
| Interactive local assistant | TTFT, decode rate, memory headroom, task quality |
| Background summarisation | End-to-end time, reliability, cost per document |
| Batch embedding / reranking | Items/s, concurrency, queue latency, memory |
| Constrained offline edge | Model fit, cold start, energy per task, offline reliability |
| Bursty hosted inference | Provisioning time, p95 latency, concurrency and price |

The decision framework rejects candidates that fail model-load, memory, quality or reliability constraints before comparing throughput and cost. Missing energy, quality or cost measurements must remain “not measured”, not guessed. Full scorecard: [AKCloud decision framework](docs/AKCLOUD_DECISION_FRAMEWORK.md).

## Known limitations and next experiments

- Single physical laptop: no broad hardware generalisation.
- Hosted CI machine: runner SKU and contention can change between runs.
- Historical values are not all repeated or token-count aligned with the new harness.
- Process RSS is not total host or accelerator memory.
- Generated-text re-tokenisation is an approximation of generation token accounting unless the runtime exposes exact generated token IDs.
- Current workflow records OpenVINO GenAI TTFT and TPOT telemetry per generation, but does not measure energy, task quality, concurrency or p95 service latency. TTFT telemetry is runtime-reported, not a full application/network first-token measurement.
- Precision conversion is not automated; each export needs architecture and quality validation.

Priority experiments:
1. Re-run the exact historical OpenVINO INT4 CPU and Iris Xe paths with a shared prompt, model revision and repeated-run protocol.
2. Add immutable model revision, environment manifest and per-run status/error capture.
3. Add TTFT, prompt processing, peak system memory and thermal/power observations.
4. Add controlled concurrency and a small task-quality suite.
5. Add cost and energy per useful task when reliable input measurements are available.
6. Expand to additional CPU, iGPU, discrete GPU and NPU devices only when the execution path is genuinely supported.

## Conversion investigation

The original local `optimum-cli export openvino` crash (access violation 0xC0000005) is documented in the companion fork:

[andiekobbietks/optimum-intel, branch edge-research-lfm25-2026](https://github.com/andiekobbietks/optimum-intel/tree/edge-research-lfm25-2026)

The crash report is a candidate for an upstream issue on huggingface/optimum-intel.

## Related research

- [weight-space-programming](https://github.com/andiekobbietks/weight-space-programming): analysis of LLMs writing neural network weights directly.
- [esp32-cisco-ot-bridge](https://github.com/andiekobbietks/esp32-cisco-ot-bridge): Industry 4.0 IoT project.
- [ai-hype-auditing](https://github.com/andiekobbietks/ai-hype-auditing): forensic methodology for auditing AI claims.
- [sovereign-edge-ai-research](https://github.com/andiekobbietks/sovereign-edge-ai-research): research portfolio connecting the threads.

## Author

**Andie Kobbie (andiekobbietks)** — AFJ / AK Build  

I investigate on-device AI inference on consumer hardware, with a focus on reproducible performance, practical deployment constraints and evidence-led compute selection. This repository records the progression from my original VivoBook experiment towards a broader, repeatable edge-AI study.

## License

Research notes and benchmark data: MIT. Model licences are separate; see [LiquidAI LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) and [OpenVINO model card](https://huggingface.co/OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov).
