# Edge-AI Performance Study Protocol

## Research question
Under which hardware, runtime, model, precision and operating conditions does local LLM inference provide the best usable service for a constrained edge deployment?

I began this study with one 2021 ASUS VivoBook (Intel Core i5-1135G7, Iris Xe, 8 GB RAM) and a falsifiable performance claim. I retain that origin as the exploratory baseline, while treating the wider protocol as a way to test whether the initial observation generalises. One laptop is not representative of all edge hardware.

## Decision unit: a workload, not a processor
Every recommendation must name the workload and service objective. Record:
- model and immutable model revision;
- architecture and published weight format / quantization;
- runtime and exact version;
- device, execution plugin and driver;
- prompt workload and requested output length;
- warm-up and measured repetitions;
- time to first token (TTFT), end-to-end latency, decode tokens/s and prompt processing rate where measurable;
- peak process RSS and system memory pressure where measurable;
- power/energy only with a named meter and method;
- quality or task-success evidence for precision comparisons.

Tokens/s alone is insufficient. A fast configuration that exceeds RAM, fails to load, produces poor output or has unacceptable tail latency is not viable.

## Evidence classes
| Class | Meaning | Permitted use |
|---|---|---|
| Measured | Raw output from a reproducible run with machine, model and runtime metadata | Comparisons within stated scope |
| Historical | Existing README result with incomplete or non-aligned protocol | Context and hypotheses, not pooled statistics |
| Derived | Transparent calculation from measured inputs | Label assumptions and formula |
| Estimated | Modelled or vendor-supplied value, not measured here | Planning only |
| Hypothesis | Proposed explanation or expectation | Test design only |

Never silently promote historical, derived, estimated or hypothetical values to measured evidence.

## Experimental design
1. Pin model repository revision and retain model configuration/tokenizer metadata.
2. Pin Python, OpenVINO, OpenVINO GenAI and benchmark dependencies.
3. Record hardware identity, OS build, driver, plugin, device string, thread settings and power mode.
4. Use the same prompt, prompt token count and output-token target for paired comparisons.
5. Warm up before measurement; record warm-up separately and exclude it from steady-state statistics.
6. Run at least 5 measured repetitions for exploration and preferably 10+ for decision-grade comparisons.
7. Randomise or alternate configuration order where practical to reduce thermal/background-load bias.
8. Record failures and timeouts. Do not delete failed runs.
9. Repeat on another day before making a provider-selection claim.
10. Publish raw JSON/CSV alongside plots and the exact analysis command.

## Fair comparisons
### Hardware
Use the same model files, immutable revision, runtime family/version, prompt, output length and device class. CPU-vs-CPU is the first baseline. Compare iGPU separately and disclose plugin/driver differences. GitHub-hosted runners are ephemeral reference machines, not a stable named CPU SKU.

### Precision
Do not infer precision from a repository name alone. Inspect model configuration, weight files and model card. Compare validated exports of the same model and architecture. Record conversion tooling and calibration data. Report quality/task outcomes alongside speed and memory. The harness does not automatically convert FP16 to INT8/INT4.

### Runtime
Keep hardware, model artefacts and workload fixed. Runtime comparisons must not be conflated with hardware comparisons.

## Statistics
For each configuration report n, mean, median, standard deviation, minimum, maximum and coefficient of variation (CV = standard deviation / mean). Show individual runs. For paired experiments, report paired differences and bootstrap confidence intervals in a later analysis stage. Do not claim statistical significance from three repetitions.

## AKCloud decision framework
Evaluate each provider candidate against workload fit, latency, capacity, sustainable throughput, reliability, cost per useful task, energy, portability, sovereignty and operational burden. No universal CPU/GPU/NPU winner is expected. The output is a workload-to-provider recommendation with evidence confidence and unresolved risks.

## Known limits
The initial study is one consumer laptop plus a hosted CI reference, not a representative hardware survey. Hosted runner hardware can change. RSS is process memory, not total system or accelerator memory. Tokenizing generated text can differ from device-side generation token accounting; record the method. Power and quality are not measured unless an instrumented workflow is added.

## Reproduction checklist
- [ ] Record commit SHA and clean/dirty state.
- [ ] Record model ID and immutable revision.
- [ ] Record runtime and dependency lock.
- [ ] Record host hardware, OS, driver, device and power mode.
- [ ] Record prompt and token-counting method.
- [ ] Preserve warm-up, every measured run, failures and raw logs.
- [ ] Generate plots from raw JSON only.
- [ ] Review evidence class before publishing a conclusion.
