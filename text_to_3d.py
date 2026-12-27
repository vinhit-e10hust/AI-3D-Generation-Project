"""Local Shap-E Text-to-3D CLI; run in the separate Shap-E environment."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def validate(prompt, seed, steps, guidance, device):
    prompt = prompt.strip()
    if not prompt or len(prompt) > 500:
        raise ValueError("Enter a prompt of 1–500 characters")
    if not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed must be an integer from 0 to 4294967295")
    if not isinstance(steps, int) or not 8 <= steps <= 128:
        raise ValueError("Steps must be an integer from 8 to 128")
    if not math.isfinite(guidance) or not 1 <= guidance <= 30:
        raise ValueError("Guidance must be between 1 and 30")
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("Device must be auto, cpu or cuda")
    return prompt


def check_environment():
    import torch
    import numpy
    import trimesh
    from shap_e.diffusion.sample import sample_latents
    from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
    from shap_e.models.download import load_model, load_config
    from shap_e.util.notebooks import decode_latent_mesh
    from mesh_inspector import inspect_to_directory
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                      "cuda_available": torch.cuda.is_available(),
                      "numpy": numpy.__version__, "trimesh": trimesh.__version__}))
    print("Shap-E and Mesh Inspector imports OK (no weights loaded).")


def export_raw_mesh(raw, out, clock=perf_counter):
    """Export original Shap-E geometry and reuse the existing inspector."""
    import trimesh
    from mesh_inspector import inspect_to_directory

    with (out / "mesh.ply").open("wb") as f:
        raw.write_ply(f)
    mesh = trimesh.load(str(out / "mesh.ply"), force="mesh", process=False)
    if not len(mesh.faces):
        raise RuntimeError("Shap-E produced an empty mesh")
    mesh.export(str(out / "mesh.obj"))
    mesh.export(str(out / "mesh.glb"))
    inspection_started = clock()
    report = inspect_to_directory(mesh, out)
    diagnostics = trimesh.load(str(out / "mesh_diagnostics.ply"), force="mesh", process=False)
    diagnostics.export(str(out / "mesh_diagnostics.glb"))
    return report, clock() - inspection_started


def sample_one(sample_latents, model, diffusion, prompt, steps, guidance, dev):
    return sample_latents(
        batch_size=1, model=model, diffusion=diffusion,
        guidance_scale=guidance, model_kwargs={"texts": [prompt]},
        progress=True, clip_denoised=True, use_fp16=dev.type == "cuda",
        use_karras=True, karras_steps=steps, sigma_min=1e-3,
        sigma_max=160, s_churn=0, device=dev,
    )


def generate(prompt, out, seed=42, steps=64, guidance=15.0, device="auto"):
    prompt = validate(prompt, seed, steps, guidance, device)
    import torch
    import trimesh
    from shap_e.diffusion.sample import sample_latents
    from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
    from shap_e.models.download import load_model, load_config
    from shap_e.util.notebooks import decode_latent_mesh
    from mesh_inspector import inspect_to_directory

    requested_device = device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the Shap-E environment; use --device cpu or install the matching PyTorch build.")
    dev = torch.device(device)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = ["mesh.ply", "mesh.obj", "mesh.glb", "mesh_quality.json",
             "mesh_diagnostics.ply", "mesh_diagnostics.glb", "generation.json"]
    if any((out / n).exists() for n in names):
        raise FileExistsError("Choose a fresh output directory; existing results are not overwritten.")
    cache = ROOT / "shap_e_model_cache"
    torch.manual_seed(seed)

    def now():
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    started = now()
    model = load_model("text300M", device=dev, cache_dir=str(cache))
    diffusion = diffusion_from_config(load_config("diffusion", cache_dir=str(cache)))
    loaded = now()
    with torch.no_grad():
        latents = sample_one(sample_latents, model, diffusion, prompt, steps, guidance, dev)
        sampled = now()
        # Release the diffusion model before decoding to reduce peak GPU memory.
        del model, diffusion
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        xm = load_model("transmitter", device=dev, cache_dir=str(cache))
        decoder_loaded = now()
        raw = decode_latent_mesh(xm, latents[0]).tri_mesh()
    decoded = now()
    report, inspection_seconds = export_raw_mesh(raw, out, now)
    finished = now()
    metadata = {
        "model": "Shap-E text300M", "prompt": prompt, "seed": seed, "steps": steps,
        "guidance_scale": guidance, "requested_device": requested_device,
        "device": device, "torch": torch.__version__,
        "initialization_seconds": round(loaded - started, 3),
        "sampling_seconds": round(sampled - loaded, 3),
        "decoder_initialization_seconds": round(decoder_loaded - sampled, 3),
        "decoding_seconds": round(decoded - decoder_loaded, 3),
        "generation_seconds": round((sampled - loaded) + (decoded - decoder_loaded), 3),
        "inspection_and_diagnostic_export_seconds": round(inspection_seconds, 3),
        "total_seconds": round(finished - started, 3),
    }
    (out / "generation.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({**metadata, **{k: v for k, v in report.items() if k != "regions"}}, indent=2))
    return report, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Check imports without downloading weights")
    p.add_argument("--prompt")
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "text_to_3d" / "cli")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--guidance-scale", type=float, default=15)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()
    if args.check:
        check_environment()
    elif args.prompt is None:
        p.error("--prompt is required unless --check is set")
    else:
        generate(args.prompt, args.output_dir, args.seed, args.steps, args.guidance_scale, args.device)


if __name__ == "__main__":
    main()
