"""Repeatable single-configuration OpenVINO GenAI benchmark.

This is an exploratory harness, not a full service-load or energy benchmark.
Generated-text re-tokenisation is explicitly recorded as an approximate token count.
"""
from __future__ import annotations
import csv, hashlib, json, os, platform, statistics, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
from huggingface_hub import snapshot_download
import openvino
import openvino_genai


def env_int(name: str, default: int, minimum: int) -> int:
    value=int(os.getenv(name,str(default)))
    if value<minimum:
        raise ValueError("{} must be >= {}".format(name,minimum))
    return value


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.getenv("GITHUB_SHA")


def text_from_result(result) -> str:
    if isinstance(result,str):
        return result
    texts=getattr(result,"texts",None)
    if texts:
        return str(texts[0])
    return str(result)


def token_count(pipeline,text: str) -> int:
    encoded=pipeline.get_tokenizer().encode(text)
    ids=getattr(encoded,"input_ids",encoded)
    return int(np.asarray(ids).size)


def main() -> None:
    model_id=os.getenv("MODEL_ID","OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov")
    model_path=os.getenv("MODEL_PATH")
    revision=os.getenv("MODEL_REVISION") or None
    device=os.getenv("DEVICE","CPU").upper()
    requested=env_int("GENERATED_TOKENS",128,1)
    repeats=env_int("REPEATS",5,1)
    prompt=os.getenv("PROMPT","Explain how an operating system manages memory. Give a concise technical answer.")
    prompt_id=os.getenv("PROMPT_ID","os-memory-concise-v1")
    if not model_path:
        model_path=str(snapshot_download(repo_id=model_id,revision=revision,token=os.getenv("HF_TOKEN") or None))
    model_dir=Path(model_path).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError("Model directory does not exist: {}".format(model_dir))
    resolved_revision=revision or (model_dir.name if model_dir.parent.name=="snapshots" else None)

    process=psutil.Process()
    memory_before=psutil.virtual_memory()
    rss_before=process.memory_info().rss
    started=time.perf_counter()
    pipeline=openvino_genai.LLMPipeline(str(model_dir),device)
    load_seconds=time.perf_counter()-started

    # Warm-up is recorded as a separate phase and excluded from measured runs.
    warmup_started=time.perf_counter()
    warmup_result=pipeline.generate(prompt,max_new_tokens=min(16,requested))
    warmup_elapsed=time.perf_counter()-warmup_started
    warmup_text=text_from_result(warmup_result)
    warmup_tokens=token_count(pipeline,warmup_text)

    runs=[]
    for index in range(repeats):
        started=time.perf_counter()
        try:
            result=pipeline.generate(prompt,max_new_tokens=requested)
            elapsed=time.perf_counter()-started
            output=text_from_result(result)
            count=token_count(pipeline,output)
            runs.append({"run":index+1,"status":"success","elapsed_seconds":round(elapsed,6),
                         "generated_tokens":count,"tokens_per_second":round(count/elapsed,4) if elapsed else None,
                         "ttft_seconds":None,"error":None})
        except Exception as exc:
            elapsed=time.perf_counter()-started
            runs.append({"run":index+1,"status":"failed","elapsed_seconds":round(max(elapsed,1e-9),6),
                         "generated_tokens":0,"tokens_per_second":0.0,"ttft_seconds":None,
                         "error":"{}: {}".format(type(exc).__name__,str(exc)[:1000])})

    rss_after=process.memory_info().rss
    memory_after=psutil.virtual_memory()
    successful=[row["tokens_per_second"] for row in runs if row["status"]=="success" and row["tokens_per_second"] is not None]
    mean=statistics.mean(successful) if successful else None
    stdev=statistics.stdev(successful) if len(successful)>1 else None
    try:
        cpu=platform.processor()
    except Exception:
        cpu="unknown"
    record={
      "schema_version":"1.0.0","evidence_class":"measured",
      "experiment_id":os.getenv("EXPERIMENT_ID",datetime.now(timezone.utc).strftime("ov-%Y%m%dT%H%M%SZ")),
      "timestamp_utc":datetime.now(timezone.utc).isoformat(),
      "commit_sha":git_commit(),
      "model":{"id":model_id,"revision":resolved_revision,"precision_label":os.getenv("PRECISION_LABEL","verify-model-card"),
               "architecture":None,"artifact_bytes":None},
      "runtime":{"name":"OpenVINO GenAI","version":getattr(openvino_genai,"__version__","unknown"),
                 "openvino_version":openvino.__version__,"python":platform.python_version(),
                 "driver":None},
      "host":{"platform":platform.platform(),"processor":cpu,"machine":platform.machine(),
              "logical_cpus":os.cpu_count(),"physical_memory_bytes":psutil.virtual_memory().total,
              "power_mode":os.getenv("POWER_MODE","not-recorded")},
      "device":{"name":device,"plugin":device,"driver_version":os.getenv("DEVICE_DRIVER_VERSION")},
      "workload":{"prompt_id":prompt_id,"prompt_sha256":hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                  "prompt_tokens":token_count(pipeline,prompt),"requested_output_tokens":requested,"concurrency":1},
      "measurement":{"warmup_runs":1,"warmup_elapsed_seconds":round(warmup_elapsed,6),
                     "warmup_generated_text_tokens_approx":warmup_tokens,
                     "token_count_method":"re-tokenise generated text with the model tokenizer; approximate, not runtime token telemetry",
                     "process_rss_before_bytes":rss_before,"process_rss_after_bytes":rss_after,
                     "process_rss_delta_bytes":rss_after-rss_before,
                     "system_memory_available_before_bytes":memory_before.available,
                     "system_memory_available_after_bytes":memory_after.available,
                     "peak_rss_bytes":None},
      "runs":runs,
      "summary":{"n_success":len(successful),"n_failed":len(runs)-len(successful),
                 "mean_tokens_per_second":round(mean,4) if mean is not None else None,
                 "median_tokens_per_second":round(statistics.median(successful),4) if successful else None,
                 "stdev_tokens_per_second":round(stdev,4) if stdev is not None else None,
                 "coefficient_of_variation":round(stdev/mean,4) if stdev is not None and mean else None,
                 "min_tokens_per_second":min(successful) if successful else None,
                 "max_tokens_per_second":max(successful) if successful else None},
      "notes":["One model/device configuration per invocation; compare only controlled runs.",
               "Model precision must be confirmed from the model artefact/configuration; no conversion is performed.",
               "Hosted CI hardware can change. Retain host metadata and workflow run identity.",
               "Process RSS is not total system or accelerator memory.",
               "TTFT, energy, quality, concurrency and thermal throttling are not measured by this harness."]
    }
    output_dir=Path("results"); output_dir.mkdir(exist_ok=True)
    (output_dir/"benchmark.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    with (output_dir/"runs.csv").open("w",newline="",encoding="utf-8") as handle:
        fields=["run","status","elapsed_seconds","generated_tokens","tokens_per_second","ttft_seconds","error"]
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(runs)
    print(json.dumps(record,indent=2))
    print("Saved results/benchmark.json and results/runs.csv")
    if not successful:
        raise RuntimeError("All measured repetitions failed; raw failure records were saved.")


if __name__=="__main__":
    main()
