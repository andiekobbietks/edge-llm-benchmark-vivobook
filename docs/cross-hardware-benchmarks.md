# Cross-hardware OpenVINO comparisons

The manual workflow has two paths. For the laptop setup, follow [VIVOBOOK_SELF_HOSTED_RUNNER.md](VIVOBOOK_SELF_HOSTED_RUNNER.md) for the Windows-specific registration and security steps:

- GitHub-hosted Ubuntu x64 CPU reference. This is a moving reference platform, not a fixed CPU SKU.
- Optional VivoBook i5-1135G7 Windows self-hosted runner, enabled only by the manual input.

## Before running

1. Use a clean, controlled machine. Close unnecessary workloads and keep the laptop on a consistent power mode.
2. Register the VivoBook runner with labels self-hosted, Windows, X64 and vivobook-i5-1135g7.
3. Install Python 3.11 x64 and ensure enough disk space for the model.
4. For CPU, ensure the OpenVINO CPU plugin is available. For Iris Xe GPU, install a compatible Intel driver and OpenVINO GPU plugin and verify that the device is visible.
5. Never expose a self-hosted runner to untrusted pull-request workflows. It executes repository code on the machine.

## Run it

1. Open Actions → OpenVINO cross-hardware benchmark → Run workflow.
2. The default is `OpenVINO/LFM2.5-1.2B-Instruct-int4-ov`, the standard INT4 OpenVINO export whose model card demonstrates CPU inference. This is deliberately distinct from the historical `int4-gq-ov` artefact, which is described as NPU-optimised and requires a compatible Core Ultra NPU driver. Your i5-1135G7 has no NPU. You can override the model ID to investigate the historical artefact, but treat a device/plugin failure as a compatibility finding, not a speed result.
3. Supply an immutable Hugging Face commit in model_revision for repeatable experiments. If blank, the repository's current default revision is downloaded and the resolved snapshot directory is recorded where available. Set precision_label to the precision declared by the selected artefact; the default is INT4 (model-card declared).
4. Start with 256 generated tokens and at least 5 repetitions. For a more stable decision, use 10 or more.
5. Enable run_vivobook only after the runner is registered and safe to execute.
6. Select CPU on both machines for the first hardware comparison. Treat the iGPU path as a separate device experiment.

The workflow is manual-only and pins OpenVINO GenAI to 2026.4.1.0. PyPI publishes CPython 3.11 wheels for Windows x64 and Linux x64. Hugging Face Hub, NumPy, psutil and jsonschema are installed from compatible releases; their exact resolved versions are captured in pip-freeze.txt for each run. For strict long-term replay, preserve that freeze file and later promote a fully hashed lock file. Hugging Face Hub, NumPy and psutil are installed from their current compatible releases; their exact resolved versions are captured in pip-freeze.txt for each run. For strict long-term replay, preserve that freeze file and later promote a fully hashed lock file.

Each run validates benchmark.json against the published JSON Schema and uploads benchmark.json, runs.csv, pip-freeze.txt and host-runtime.txt. Upload steps run even when a benchmark repetition fails, preserving available failure evidence. Keep these files with the workflow run URL and commit SHA. The artifacts are retained for 90 days by the workflow configuration; download and archive important evidence before expiry.

## What is measured

- Model load time.
- Warm-up duration and generated-token count.
- Per-run wall-clock generation duration, exact generated-token counts and runtime throughput calculated from OpenVINO GenAI telemetry.
- Process RSS before/after and system available memory before/after.
- Host, runtime, Python and model revision metadata.
- Successful and failed repetitions.

Important measurement limitations:
- OpenVINO GenAI generated-token counts, TTFT and TPOT are recorded from the runtime's performance metrics. Wall-clock throughput is reported separately. If a runtime does not expose generated-token telemetry, the harness falls back to approximate re-tokenisation and records that method.
- RSS before/after is not peak RSS and is not total host or accelerator memory.
- TTFT and TPOT are runtime-reported metrics, not full application/network latency. Prompt processing rate, energy, task quality, concurrency, thermal throttling and p95 service latency are not measured yet.
- A GitHub-hosted runner may change hardware between runs.
- A workflow run that fails before producing benchmark.json is not a usable performance result.

## Precision comparisons

This workflow benchmarks the model in the precision in which its repository was published. It does not automatically convert FP32/FP16 models into INT8 or INT4. Do not label a result INT4, INT8 or FP16 unless the model card and artefact configuration confirm it. Hybrid model conversion support must be verified rather than assumed.

For a precision comparison, use compatible exports of the same model architecture and immutable source revision. Keep hardware, runtime, prompt and output target fixed. Include a task-quality evaluation before deciding that a faster lower-precision model is better.

## Visualise results

Download each benchmark.json artifact. Install Matplotlib and run:

    python -m pip install matplotlib jsonschema
    python analysis/visualize_results.py path/to/benchmark-a.json path/to/benchmark-b.json --out figures/generated

Validate the artefact first with `python analysis/validate_results.py path/to/benchmark.json`. The analysis creates:
- throughput-distribution plot with run-level spread;
- throughput vs process-RSS plot when RSS data is available;
- summary.json with n, mean, median, standard deviation and coefficient of variation.

The visualiser consumes real result JSON only. It does not generate synthetic data or mix the historical README values into new repeated-run measurements.

## Fair-comparison rules

- Same model ID and immutable revision for hardware comparisons.
- Same prompt identity, prompt tokens and requested output length.
- Same runtime family/version where the comparison is intended to isolate hardware.
- Same device class for CPU-vs-CPU comparisons.
- Keep model precision and conversion provenance explicit.
- Compare distributions and failure rates, not only means.
- Re-run on another day before making a provider-selection claim.

See STUDY_PROTOCOL.md for the complete protocol and AKCLOUD_DECISION_FRAMEWORK.md for how results inform workload placement.
