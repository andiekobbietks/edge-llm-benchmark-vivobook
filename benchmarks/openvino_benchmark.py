"""Reproducible OpenVINO GenAI benchmark for one downloaded model/device pair."""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
from huggingface_hub import snapshot_download
import openvino
import openvino_genai


def env_int(name: str, default: int, minimum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def text_from_result(result) -> str:
    if isinstance(result, str):
        return result
    texts = getattr(result, "texts", None)
    if texts:
        return str(texts[0])
    return str(result)


def token_count(pipeline, text: str) -> int:
    encoded = pipeline.get_tokenizer().encode(text)
    ids = getattr(encoded, "input_ids", encoded)
    return int(np.asarray(ids).size)


def main() -> None:
    model_id = os.getenv("MODEL_ID", "OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov")
    model_path = os.getenv("MODEL_PATH")
    device = os.getenv("DEVICE", "CPU").upper()
    generated_tokens = env_int("GENERATED_TOKENS", 128, 1)
    repeats = env_int("REPEATS", 3, 1)
    prompt = os.getenv(
        "PROMPT",
        "Explain how an operating system manages memory. Give a concise technical answer.",
    )

    if not model_path:
        model_path = str(
            snapshot_download(
                repo_id=model_id,
                token=os.getenv("HF_TOKEN") or None,
            )
        )
    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    process = psutil.Process()
    rss_before = process.memory_info().rss
    start_load = time.perf_counter()
    pipeline = openvino_genai.LLMPipeline(str(model_dir), device)
    load_seconds = time.perf_counter() - start_load

    # Warm-up is deliberately excluded from measured repetitions.
    warmup = pipeline.generate(prompt, max_new_tokens=min(16, generated_tokens))
    warmup_text = text_from_result(warmup)

    runs = []
    for index in range(repeats):
        started = time.perf_counter()
        result = pipeline.generate(prompt, max_new_tokens=generated_tokens)
        elapsed = time.perf_counter() - started
        output = text_from_result(result)
        count = token_count(pipeline, output)
        runs.append(
            {
                "run": index + 1,
                "elapsed_seconds": round(elapsed, 6),
                "generated_tokens": count,
                "tokens_per_second": round(count / elapsed, 4) if elapsed else None,
            }
        )

    rss_after = process.memory_info().rss
    speeds = [item["tokens_per_second"] for item in runs if item["tokens_per_second"]]
    record = {
        "schema_version": "1.0",
        "model_id": model_id,
        "model_path": str(model_dir),
        "precision_label": os.getenv("PRECISION_LABEL", "model-as-published"),
        "device": device,
        "runner": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "openvino": openvino.__version__,
            "openvino_genai": getattr(openvino_genai, "__version__", "unknown"),
            "logical_cpus": os.cpu_count(),
        },
        "settings": {
            "generated_tokens_requested": generated_tokens,
            "repeats": repeats,
            "prompt": prompt,
        },
        "load_seconds": round(load_seconds, 4),
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "rss_delta_bytes": rss_after - rss_before,
        "runs": runs,
        "summary": {
            "mean_tokens_per_second": round(statistics.mean(speeds), 4) if speeds else None,
            "median_tokens_per_second": round(statistics.median(speeds), 4) if speeds else None,
            "min_tokens_per_second": round(min(speeds), 4) if speeds else None,
            "max_tokens_per_second": round(max(speeds), 4) if speeds else None,
            "mean_generated_tokens": round(
                statistics.mean(item["generated_tokens"] for item in runs), 2
            ),
        },
        "notes": [
            "Compare only runs using the same model revision, prompt, generated-token setting and device class.",
            "Hosted runner results are not a substitute for the VivoBook's local measurements.",
            "The model repository's quantization is reported as published; this script does not convert FP32/FP16 models into INT8 or INT4.",
            "RSS delta is process resident-memory change, not total system RAM consumption.",
        ],
    }

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    json_path = output_dir / "benchmark.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    csv_path = output_dir / "runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["run", "elapsed_seconds", "generated_tokens", "tokens_per_second"],
        )
        writer.writeheader()
        writer.writerows(runs)

    print(json.dumps(record, indent=2))
    print(f"Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
