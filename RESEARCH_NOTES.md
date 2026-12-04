# Edge Inference Research Notes — LFM2.5-1.2B on a 2021 Consumer Laptop

**Researcher:** Andie Kobbie (andiekobbietks)
**Study type:** Researcher-led exploratory benchmark; initial single-device investigation
**Date:** 2026-11-03
**Hardware:** ASUS VivoBook, Intel Core i5-1135G7 (4 cores / 8 threads, Tiger Lake, 2021), Intel Iris Xe Graphics (80 EUs, integrated), 8 GB DDR4, Windows 10 Home 19045
**Software stack tested:** Ollama 0.40.13, OpenVINO 2026.4.1, optimum-intel 2.2.0 (stable) + 2.3.0.dev0 (cloned from huggingface/optimum-intel), Python 3.12.10, Node 24.20.0
**Model:** LiquidAI LFM2.5-1.2B-Instruct (hybrid conv + attention, 1.2B params)

---

## Research motivation and scope

I began this investigation to test a practical question: could a relatively small language model deliver interactive local inference on a modest consumer laptop, without requiring a discrete GPU? I chose my 2021 ASUS VivoBook because it represents hardware that is already owned and available, rather than a specialist benchmark workstation. The initial work was exploratory and device-specific. It should not be read as a representative survey of edge hardware.

My contribution was to configure and compare local inference paths, investigate model and runtime compatibility, tune CPU execution, record memory behaviour, and publish the resulting observations and reproducibility material. The figures below are historical measurements from that initial investigation; they are not pooled with the repository's later scripted benchmark runs.

## Experimental work performed

1. **Hardware verification** — measured real CPU/RAM/GPU/Vulkan state on the VivoBook: 7.7 GB RAM (0.27 GB free at start), Intel Iris Xe with Vulkan 1.2.198 (conformance 1.2.6.1), AVX2 supported.
2. **Ollama path (Vulkan on iGPU)** — installed Ollama 0.40.13, set `OLLAMA_VULKAN=1` + `OLLAMA_IGPU_ENABLE=1`, imported the local GGUF (`LFM2.5-1.2B-Instruct-Q8_0.gguf`, 1.19 GB) as `lfm2.5`. Measured decode throughput with `--verbose`:
   - Q8_0 on CPU (AVX2): **28.0 tok/s**
   - Q8_0 on GPU (Vulkan, 100% offload): **14.5 tok/s** (slower than CPU)
3. **Ollama path (Q4 on CPU)** — downloaded `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` (663 MB, from `LiquidAI/LFM2.5-1.2B-Instruct-GGUF`), imported as `lfm2.5-q4`. Measured:
   - Q4_0 on CPU (AVX2, 100% CPU): **38.3 tok/s**
4. **OpenVINO path (pre-converted int4)** — downloaded `OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov` (int4 group-quantized, group_size 128, NNCF). Ran with `openvino-genai` `LLMPipeline`:
   - int4 on CPU: **40.96 tok/s** (first to cross 40)
   - int4 on iGPU: **15.28 tok/s** (again slower than CPU)
5. **OpenVINO path (local conversion attempt)** — attempted `optimum-cli export openvino` (int8 and int4) on the HF model `LiquidAI/LFM2.5-1.2B-Instruct`. **Crashed with access violation (exit -1073741819)** on both stable (2.2.0) and dev (2.3.0.dev0, cloned from `huggingface/optimum-intel`). Root cause: LFM2.5 hybrid architecture (convolutions + attention) not fully supported by optimum-intel on Windows for this model.
6. **Thread tuning** — tested OMP_NUM_THREADS variants: 4 threads → 34.96 tok/s, 8 threads → 40.85 tok/s. Best: **8 threads, ~41 tok/s**.
7. **RAM / browser tabs** — measured: model footprint 819 MB (Ollama Q4) / 638 MB (OpenVINO int4). With model loaded and Chrome closed: 2.23 GB free → ~14 light Firefox tabs, ~9 medium, ~4 heavy.

## Initial question and interpretation

I began by checking the claim: "LFM2.5-1.2B runs at 40–70 tok/s on an Intel i5-1135G7 + Iris Xe via Vulkan, natively, no complex setup." I wanted to test that claim on a real 2021-era 8 GB laptop and document the setup required to reproduce the result.

These observations are useful as a case study of one constrained device and software stack. I have not established how representative they are of other laptops, model families or operating systems. I also have not conducted a systematic literature review proving that other edge-AI studies overlook this hardware category.

## What the initial experiment suggests

On this **one 2021 8 GB consumer laptop**, I recorded:

1. **The tested CPU paths were faster than the tested iGPU paths.** Ollama Vulkan and OpenVINO on Iris Xe were slower than CPU execution in these runs. This does not establish a general CPU-over-GPU rule; the result is specific to this model, device, runtime, drivers and configuration.
2. **The 40 tok/s threshold is only reachable with OpenVINO int4 on CPU** (40.96), not with Vulkan (38.3 max for Q4). Runtime choice matters as much as quantization.
3. **Quantization scaling is roughly linear**: Q4 ≈ 1.4× Q8 throughput on CPU.
4. **The attempted local conversion failed in this environment.** Both tested Optimum Intel versions terminated with an access violation during export. This records an observed compatibility failure, not a confirmed root cause. The pre-converted OpenVINO artefact used in the successful inference run avoided that export path.
5. **No NPU was available in this test system.** The VivoBook's i5-1135G7 platform has no integrated NPU, so these experiments cover CPU and Iris Xe GPU execution only.
6. **Practical budget**: a 0.64 GB int4 model leaves ~1.4–2.2 GB for the OS + browser. With Chrome open, only ~4–9 Firefox tabs remain viable alongside the model.

## Reproduction commands

```powershell
# Ollama (CPU, Q4)
$env:OLLAMA_NUM_GPU="0"
ollama create lfm2.5-q4 -f ModelfileQ4
ollama run lfm2.5-q4 "..." --verbose

# OpenVINO (CPU, int4, pre-converted)
pip install openvino-genai
python -c "from openvino_genai import LLMPipeline; p=LLMPipeline('ov_model','CPU'); print(p.generate('...', max_new_tokens=300))"
```

## Files referenced

- `ov_model/` — OpenVINO int4 IR (downloaded from `OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov`)
- `ov_bench.py`, `ov_opt.py`, `ov_var.py` — benchmark scripts (in temp, not committed)
- `Modelfile`, `ModelfileQ4` — Ollama model definitions (in temp, not committed)

## Compatibility report

This repository is an independent benchmark and research record, not a fork of `huggingface/optimum-intel`. During the initial investigation, I encountered an access violation while attempting to export LiquidAI's LFM2.5 model with Optimum Intel on Windows. I documented the issue for the upstream maintainers at https://github.com/huggingface/optimum-intel/issues/2102. The report records the environment and observed failure; it should not be read as proof of a general unsupported-architecture root cause.
