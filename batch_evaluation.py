"""Local Shap-E batch benchmark. Samples all latents before decoding (one model on GPU at a time)."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
from time import perf_counter
import traceback

from text_to_3d import ROOT, validate, sample_one, export_raw_mesh

METRICS = ("vertices", "faces", "edges", "boundary_edges", "boundary_regions",
           "boundary_loops", "boundary_edge_ratio", "non_manifold_edges",
           "edge_closed", "winding_consistent", "degenerate_faces", "duplicate_faces",
           "basic_checks_pass")
FIELDS = ("prompt_id", "category", "prompt", "seed", "model", "device", "steps",
          "guidance_scale", "status", "error", "mesh_dir", "sampling_seconds",
          "decoding_seconds", "generation_seconds", "inspection_and_diagnostic_export_seconds",
          "active_seconds", *METRICS)

def read_prompts(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"prompt_id", "category", "prompt"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires prompt_id, category, prompt columns")
        rows = []
        seen = set()
        for row in reader:
            item = {k: (row[k] or "").strip() for k in ("prompt_id", "category", "prompt")}
            name = item["prompt_id"]
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
                raise ValueError(f"Invalid prompt_id: {name!r}")
            if name.lower() in seen:
                raise ValueError(f"Duplicate prompt_id: {name}")
            seen.add(name.lower())
            if not item["category"]:
                raise ValueError(f"Missing category for {name}")
            validate(item["prompt"], 42, 64, 15, "cpu")
            rows.append(item)
    if not rows:
        raise ValueError("Prompt CSV is empty")
    return rows


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_results(folder, rows):
    path = folder / "results.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


class ShapEBackend:
    def __init__(self, device):
        import torch
        from shap_e.diffusion.sample import sample_latents
        from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
        from shap_e.models.download import load_model, load_config
        from shap_e.util.notebooks import decode_latent_mesh
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the Shap-E PyTorch build.")
        self.dev = torch.device(self.device)
        self.cache = str(ROOT / "shap_e_model_cache")
        self.sample_latents = sample_latents
        self.diffusion_from_config = diffusion_from_config
        self.load_model, self.load_config = load_model, load_config
        self.decode_latent_mesh = decode_latent_mesh
        self.model = self.diffusion = self.decoder = None
        self.info = {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None}

    def sync(self):
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize()

    def clear(self):
        if self.dev.type == "cuda":
            self.torch.cuda.empty_cache()

    def load_sampler(self):
        self.model = self.load_model("text300M", device=self.dev, cache_dir=self.cache)
        self.diffusion = self.diffusion_from_config(self.load_config("diffusion", cache_dir=self.cache))
        self.sync()

    def sample(self, row):
        # Reset after loading models; each batch job has its own seed.
        self.torch.manual_seed(row["seed"])
        with self.torch.no_grad():
            latent = sample_one(self.sample_latents, self.model, self.diffusion, row["prompt"],
                                row["steps"], row["guidance_scale"], self.dev)[0].detach().cpu()
        self.sync()
        return latent

    def release_sampler(self):
        self.model = self.diffusion = None
        self.clear()

    def load_decoder(self):
        self.decoder = self.load_model("transmitter", device=self.dev, cache_dir=self.cache)
        self.sync()

    def decode(self, latent):
        with self.torch.no_grad():
            raw = self.decode_latent_mesh(self.decoder, latent.to(self.dev)).tri_mesh()
        self.sync()
        return raw

    def close(self):
        self.model = self.diffusion = self.decoder = None
        self.clear()


def run_batch(prompts, seeds, steps, guidance, device, folder,
              backend_factory=ShapEBackend, exporter=export_raw_mesh):
    if not prompts or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need prompts and unique seeds")
    if len(prompts) * len(seeds) > 200:
        raise ValueError("Limit each batch to 200 jobs to bound host latent memory")
    rows = []
    for p in prompts:
        for seed in seeds:
            validate(p["prompt"], seed, steps, guidance, device)
            rows.append({**p, "seed": seed, "model": "Shap-E text300M", "device": device,
                         "steps": steps, "guidance_scale": guidance, "status": "pending",
                         "mesh_dir": f"meshes/{p['prompt_id']}/seed_{seed}"})
    folder = Path(folder).resolve()
    # Never overwrite an existing experiment, including partial results.
    folder.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    config = {"status": "running", "model": "Shap-E text300M", "requested_device": device,
              "steps": steps, "guidance_scale": guidance, "seeds": list(seeds),
              "planned_jobs": len(rows), "prompt_ids": [p["prompt_id"] for p in prompts]}
    atomic_json(folder / "run.json", config)
    write_results(folder, rows)
    backend = None
    latents = {}
    def fail(row, stage, exc):
        row.update(status="failed", error=f"{stage}: {type(exc).__name__}: {exc}")
        print(row["error"], file=sys.stderr, flush=True)
        with (folder / "errors.log").open("a", encoding="utf-8") as f:
            f.write(f"{row['mesh_dir']} — {stage}\n{traceback.format_exc()}\n")

    try:
        backend = backend_factory(device)
        config.update(device=backend.device, **backend.info)
        for row in rows:
            row["device"] = backend.device
        t = perf_counter()
        backend.load_sampler()
        config["sampler_load_seconds"] = round(perf_counter() - t, 3)
        atomic_json(folder / "run.json", config)
        for i, row in enumerate(rows):
            print(f"[sample {i+1}/{len(rows)}] {row['prompt_id']} seed={row['seed']}", flush=True)
            t = perf_counter()
            try:
                latents[i] = backend.sample(row)
                row.update(status="sampled", sampling_seconds=round(perf_counter() - t, 3))
            except Exception as exc:
                fail(row, "sampling", exc)
            write_results(folder, rows)
        backend.release_sampler()
        if latents:
            t = perf_counter()
            backend.load_decoder()
            config["decoder_load_seconds"] = round(perf_counter() - t, 3)
            atomic_json(folder / "run.json", config)
        for i, row in enumerate(rows):
            if i not in latents:
                continue
            print(f"[decode {i+1}/{len(rows)}] {row['prompt_id']} seed={row['seed']}", flush=True)
            t = perf_counter()
            try:
                raw = backend.decode(latents.pop(i))
                decoded = perf_counter()
                out = folder / row["mesh_dir"]
                out.mkdir(parents=True)
                report, inspection = exporter(raw, out)
                finished = perf_counter()
                decoding = decoded - t
                row.update({key: report[key] for key in METRICS})
                row.update(decoding_seconds=round(decoding, 3),
                           generation_seconds=round(row["sampling_seconds"] + decoding, 3),
                           inspection_and_diagnostic_export_seconds=round(inspection, 3),
                           active_seconds=round(row["sampling_seconds"] + finished - t, 3))
                # Metadata includes actual device and timing; shared model loads are in run.json.
                metadata = {k: v for k, v in row.items() if k not in METRICS and k != "status"}
                metadata.update(requested_device=device, **backend.info)
                atomic_json(out / "generation.json", metadata)
                row["status"] = "ok"
            except Exception as exc:
                fail(row, "decode/export", exc)
            write_results(folder, rows)
        config["status"] = "completed" if all(r["status"] == "ok" for r in rows) else "completed_with_errors"
    except KeyboardInterrupt:
        config["status"] = "interrupted"
        raise
    except Exception as exc:
        config.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        latents.clear()
        if backend is not None:
            backend.close()
        config.update(ok_jobs=sum(r["status"] == "ok" for r in rows),
                      failed_jobs=sum(r["status"] == "failed" for r in rows),
                      incomplete_jobs=sum(r["status"] in ("pending", "sampled") for r in rows),
                      wall_seconds=round(perf_counter() - started, 3))
        write_results(folder, rows)
        atomic_json(folder / "run.json", config)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", type=Path, default=ROOT / "prompts.csv")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--guidance-scale", type=float, default=15)
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    p.add_argument("--limit", type=int, help="Only process the first N prompts (smoke test)")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    prompts = read_prompts(a.prompts)[:a.limit]
    rows = run_batch(prompts, a.seeds, a.steps, a.guidance_scale, a.device, a.output_dir)
    print(f"Results: {a.output_dir / 'results.csv'}")
    if any(r["status"] != "ok" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
