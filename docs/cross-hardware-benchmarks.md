# Cross-hardware OpenVINO comparisons

The `OpenVINO cross-hardware benchmark` workflow runs the same Hugging Face OpenVINO GenAI model on:

- GitHub-hosted Ubuntu x64 CPU runner.
- The VivoBook i5-1135G7, when its self-hosted runner is explicitly enabled.

## Run it

1. Open **Actions → OpenVINO cross-hardware benchmark → Run workflow**.
2. Keep the default model ID for the existing LFM2.5-1.2B INT4 OpenVINO export.
3. Set generated tokens and repetitions. Use at least 3 repetitions for exploratory comparisons; 5–10 is better for more stable results.
4. Enable `run_vivobook` only after registering the laptop as a self-hosted runner with the labels `self-hosted`, `Windows`, `X64`, and `vivobook-i5-1135g7`.
5. Select CPU for the first apples-to-apples CPU comparison. Select GPU only if the Intel GPU plugin is installed and the device is visible to OpenVINO.

Each job uploads `benchmark.json` and `runs.csv`. Download both artifacts to compare the mean/median throughput, per-run variance, load time and process RSS delta.

## Precision comparisons

The workflow accepts a Hugging Face model repository ID, so you can run separate workflow executions against compatible OpenVINO GenAI exports (for example, FP16, INT8 or INT4) and compare their artifacts. The default is the known INT4 export:

`OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov`

**Important:** this harness benchmarks the model in the precision in which its repository was published. It does not automatically convert one model into FP32, INT8 and INT4. Do not label results FP32/INT8/INT4 unless the model card/configuration confirms that precision. LFM2.5 is a hybrid architecture, so conversion support must be verified for each export rather than assumed.

For a fair precision comparison, keep hardware, model revision, prompt, generated token count, warm-up policy and repetitions fixed. For a fair hardware comparison, use the exact same model revision and device type (CPU on both runners). GitHub-hosted runner hardware can change over time, so retain the runner metadata with every result.

## VivoBook runner safety

A self-hosted runner executes repository workflow code on your machine. Register it only for a repository you control, keep it powered and connected during the run, and do not enable it for untrusted pull requests. The workflow only targets the self-hosted machine when the manual `run_vivobook` input is enabled.

The runner must have Python 3.11+, Git, sufficient free disk space for the model, and the OpenVINO CPU plugin. For the GPU option, install a compatible Intel GPU driver and OpenVINO GPU plugin first.

## Existing reference measurements

The repository README records historical measurements including 40.96 tok/s for OpenVINO INT4 CPU (8 threads), 34.96 tok/s (4 threads), and 15.28 tok/s on Iris Xe. These are reference measurements, not results from this workflow. The new harness adds repeated runs and machine/software metadata; do not compare the numbers as directly equivalent until the prompts, token counting and runtime versions are aligned.
