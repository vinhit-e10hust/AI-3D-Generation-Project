"""Compare genuine batch results by experiment, configuration, and complexity."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from batch_evaluation import FIELDS

def read_results(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Not a batch results CSV: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty results: {path}")
    seen = set()
    for row in rows:
        if row["status"] not in {"ok", "failed", "pending", "sampled"}:
            raise ValueError(f"Unexpected status: {row['status']}")
        key = (row["prompt_id"], row["seed"])
        if key in seen:
            raise ValueError(f"Duplicate job: {key} in {path}")
        seen.add(key)
        if row["status"] == "ok":
            for field in ("boundary_edges", "edges", "non_manifold_edges"):
                row[field] = int(row[field])
                if row[field] < 0:
                    raise ValueError(f"Invalid count: {field}")
            for field in ("boundary_edge_ratio", "generation_seconds", "active_seconds"):
                row[field] = float(row[field])
                if not math.isfinite(row[field]) or row[field] < 0:
                    raise ValueError(f"Invalid value: {field}")
            if row["edges"] <= 0 or not math.isclose(row["boundary_edge_ratio"],
                    row["boundary_edges"] / row["edges"], rel_tol=1e-6, abs_tol=1e-9) or row["boundary_edge_ratio"] > 1:
                raise ValueError(f"Inconsistent boundary ratio for {key}")
            if row["basic_checks_pass"].lower() not in ("true", "false"):
                raise ValueError(f"Invalid basic_checks_pass for {key}")
            row["basic_checks_pass"] = row["basic_checks_pass"].lower() == "true"
    return rows


def summarize(rows):
    good = [r for r in rows if r["status"] == "ok"]
    n = len(good)
    def rate(predicate):
        return 100 * sum(predicate(r) for r in good) / n if n else None
    return {
        "planned": len(rows), "successful": n,
        "failed": sum(r["status"] == "failed" for r in rows),
        "incomplete": sum(r["status"] in ("sampled", "pending") for r in rows),
        "completion_pct": 100 * n / len(rows),
        "zero_boundary_pct": rate(lambda r: r["boundary_edges"] == 0),
        "basic_pass_pct": rate(lambda r: r["basic_checks_pass"]),
        "nonmanifold_pct": rate(lambda r: r["non_manifold_edges"] > 0),
        "mean_boundary_ratio_pct": 100 * mean(r["boundary_edge_ratio"] for r in good) if n else None,
        "median_generation_seconds": median(r["generation_seconds"] for r in good) if n else None,
        "mean_generation_seconds": mean(r["generation_seconds"] for r in good) if n else None,
        "mean_active_seconds": mean(r["active_seconds"] for r in good) if n else None,
    }


def build_summary(paths):
    results = []
    for path in paths:
        path = Path(path)
        rows = read_results(path)
        groups = {}
        for row in rows:
            key = (row["model"], row["device"], row["steps"], row["guidance_scale"])
            groups.setdefault(key, []).append(row)
        for (model, device, steps, guidance), group in groups.items():
            categories = sorted({r["category"] for r in group})
            base = {"experiment": str(path.resolve()), "model": model, "device": device,
                    "steps": steps, "guidance_scale": guidance}
            results.append({**base, "scope": "overall", "category": "", **summarize(group)})
            for cat in categories:
                results.append({**base, "scope": "category", "category": cat,
                                **summarize([r for r in group if r["category"] == cat])})
            for prompt_id in sorted({r["prompt_id"] for r in group}):
                results.append({**base, "scope": "prompt", "category": prompt_id,
                                **summarize([r for r in group if r["prompt_id"] == prompt_id])})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    a = p.parse_args()
    summaries = build_summary(a.inputs)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    (a.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (a.output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    from evaluation_dashboard import render_dashboard
    (a.output_dir / "report.html").write_text(render_dashboard(summaries), encoding="utf-8")
    print(f"Report: {a.output_dir / 'report.html'}")


if __name__ == "__main__":
    main()
