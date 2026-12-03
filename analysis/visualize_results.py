"""Evidence-led plots from benchmark JSON files. No synthetic data is generated."""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path
import matplotlib.pyplot as plt


def load_records(paths):
    records=[]
    for path in paths:
        data=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data.get("runs"), list) or not data["runs"]:
            raise ValueError(f"{path}: no per-run measurements")
        records.append((path,data))
    return records


def describe(data):
    host=data.get("host",data.get("runner",{}))
    device=data.get("device","unknown")
    if isinstance(device,dict):
        device=device.get("name",device.get("plugin","unknown"))
    model=data.get("model",{})
    model_id=model.get("id",data.get("model_id","model")) if isinstance(model,dict) else str(model)
    return "{} | {} | {}".format(host.get("processor",host.get("machine","host")),device,model_id.split("/")[-1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path,help="one or more benchmark JSON files")
    parser.add_argument("--out",type=Path,default=Path("figures/generated"))
    args=parser.parse_args()
    records=load_records(args.inputs)
    args.out.mkdir(parents=True,exist_ok=True)

    names=[]; distributions=[]
    for path,data in records:
        values=[float(row["tokens_per_second"]) for row in data["runs"]
                if row.get("status","success")=="success" and row.get("tokens_per_second") is not None]
        if values:
            names.append(describe(data)); distributions.append(values)
    if not distributions:
        raise ValueError("No successful throughput measurements found")
    fig,ax=plt.subplots(figsize=(11,max(4,0.7*len(names))))
    ax.boxplot(distributions,labels=names,showmeans=True,showfliers=True)
    ax.set_xlabel("Host / device / model")
    ax.set_ylabel("Generated tokens per second")
    ax.set_title("Decode throughput: run-level distribution")
    ax.grid(axis="x",alpha=.2); fig.tight_layout()
    fig.savefig(args.out/"throughput-distributions.png",dpi=180); plt.close(fig)

    points=[]
    for path,data in records:
        values=[float(row["tokens_per_second"]) for row in data["runs"]
                if row.get("status","success")=="success" and row.get("tokens_per_second") is not None]
        memory=data.get("measurement",{}).get("peak_rss_bytes") or data.get("measurement",{}).get("process_rss_after_bytes") or data.get("rss_after_bytes")
        if values and memory is not None:
            points.append((statistics.median(values),float(memory)/1024**3,describe(data)))
    if points:
        fig,ax=plt.subplots(figsize=(10,6))
        for x,y,name in points:
            ax.scatter(x,y); ax.annotate(name,(x,y),xytext=(6,5),textcoords="offset points",fontsize=8)
        ax.set_xlabel("Median decode throughput (tokens/s)")
        ax.set_ylabel("Process RSS after run (GiB; not peak, total system or accelerator memory)")
        ax.set_title("Throughput–memory trade-off (only where memory was recorded)")
        ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(args.out/"throughput-memory.png",dpi=180); plt.close(fig)

    summary=[]
    for path,data in records:
        values=[float(row["tokens_per_second"]) for row in data["runs"]
                if row.get("status","success")=="success" and row.get("tokens_per_second") is not None]
        if not values: continue
        mean=statistics.mean(values)
        sd=statistics.stdev(values) if len(values)>1 else None
        summary.append({"source":str(path),"label":describe(data),"n":len(values),
                        "mean_tok_s":mean,"median_tok_s":statistics.median(values),
                        "stdev_tok_s":sd,"cv":sd/mean if sd is not None and mean else None})
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Wrote plots and summary to {}".format(args.out))


if __name__=="__main__":
    main()
