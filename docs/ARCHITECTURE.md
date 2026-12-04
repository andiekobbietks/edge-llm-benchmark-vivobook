# Study architecture and evidence lifecycle

## End-to-end evidence flow

```mermaid
flowchart TD
  A[Study question and workload] --> B[Protocol and pinned configuration]
  B --> C[Model artefact and immutable revision]
  C --> D[Benchmark runner]
  D --> E[Raw run JSON and per-run CSV]
  E --> F[Schema validation]
  F --> G[Analysis and uncertainty summaries]
  G --> H[Visual report: throughput, latency, memory, repeatability]
  H --> I[Evidence review]
  I --> J[AKCloud workload-to-provider decision]
  I --> K[New experiment / unresolved question]
```

## Experiment dimensions

```mermaid
flowchart LR
  W[Workload] --> M[Model and revision]
  W --> P[Prompt and output budget]
  M --> R[Runtime and version]
  R --> D[Device and driver]
  D --> H[Host, OS and power]
  P --> X[Repeated runs]
  H --> X
  X --> O[Raw evidence]
  O --> S[Statistics and caveats]
```

## Separation of concerns
- Runner executes a declared configuration and emits raw evidence.
- Schema defines the minimum machine-readable record.
- Analysis consumes records without inventing measurements.
- Visualisation presents distributions and trade-offs; it never substitutes illustrative data for measured results.
- Decision record maps evidence to an AKCloud workload and records confidence and gaps.

## Planned maturity path
1. M0 Origin: one laptop, manually captured baseline and original README.
2. M1 Repeatability: scripted warm-up, repetitions, metadata and raw artefacts.
3. M2 Comparability: pinned model revisions, environment manifests, schema validation and paired tests.
4. M3 Operational relevance: concurrency, TTFT, memory headroom, failure rate, thermal and energy measurement.
5. M4 Provider decision: cost-per-useful-task, service-level objectives and workload-to-provider matrix.

I am using this maturity path to distinguish what I have already investigated from what remains planned. The repository contains M0 historical measurements and an M1 benchmark harness. M2–M4 are roadmap stages, not completed capabilities; I will only mark them complete when the corresponding evidence and implementation are present.
