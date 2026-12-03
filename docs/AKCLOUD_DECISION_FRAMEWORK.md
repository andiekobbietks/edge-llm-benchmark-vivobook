# AKCloud compute-provider decision framework

This is a decision framework, not a claim that the current benchmark has measured every dimension.

## Workload profiles
| Profile | Primary objective | Evidence required |
|---|---|---|
| Interactive local assistant | Low TTFT, acceptable decode speed, privacy/locality | TTFT distribution, decode rate, memory headroom, task quality |
| Background summarisation | Cost per completed document, reliability | End-to-end latency, failure rate, cost and energy per document |
| Batch embedding / reranking | Throughput and concurrency | Items/s, queue latency, memory and scaling under concurrency |
| Constrained offline edge | Model fit, availability, energy | Peak RAM, cold start, energy per task, offline reliability |
| Bursty hosted inference | Scale-up latency and cost | Provisioning time, concurrency, p95 latency, price per useful task |

## Decision scorecard
| Dimension | Suggested measure | AKCloud implication |
|---|---|---|
| Latency | TTFT p50/p95; end-to-end p50/p95 | Interactive suitability |
| Decode | Tokens/s under fixed workload | Streaming experience |
| Capacity | Peak RSS + system/accelerator memory headroom | Safe placement and concurrency |
| Reliability | Success rate, timeout rate, run-to-run CV | Provider confidence |
| Efficiency | Joules/task, tokens/J | Power and operating cost |
| Economics | Currency per 1,000 tokens or useful task | Placement and routing |
| Quality | Task success / evaluation score | Precision and model suitability |
| Operations | Driver/runtime support, cold start, observability | Deployment complexity |
| Governance | Data locality, retention, access control | Sovereignty constraints |

## Decision rule
1. Eliminate candidates that fail model-load, memory, quality or reliability constraints.
2. Among viable candidates, compare latency and throughput against the workload SLO.
3. Compare cost and energy only with measured or sourced inputs and disclose provenance.
4. Prefer the least operationally complex candidate that meets the workload objective with headroom.
5. Record confidence, assumptions, evidence links and a re-test trigger.

## Current evidence boundary
Historical README measurements suggest CPU execution was faster than the tested Iris Xe path for this specific 1.2B model and software stack. This is a useful hypothesis for AKCloud placement policy, not a universal rule. Align model revisions, prompts, token counts, runtime versions and repetition counts before strengthening the conclusion.
