"""Launch Shap-E in a separate interpreter, without importing its dependencies."""
import json
import os
from pathlib import Path
import subprocess
import uuid

from text_to_3d import validate

ROOT = Path(__file__).resolve().parent


def shap_e_python(root=ROOT):
    override = os.environ.get("SHAP_E_PYTHON")
    if override:
        path = Path(override).expanduser()
    else:
        path = root / ".venv-shap-e" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not path.is_file():
        raise FileNotFoundError(f"Shap-E interpreter not found: {path}. See TEXT_TO_3D.md.")
    return path.absolute()


def run_text_job(prompt, seed, steps, guidance, device, *, root=ROOT, interpreter=None):
    prompt = validate(prompt, seed, steps, guidance, device)
    python = Path(interpreter).absolute() if interpreter else shap_e_python(root)
    root = Path(root).resolve()
    folder = root / "outputs" / "text_to_3d" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    log = folder / "generation.log"
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    command = [str(python), "-u", str(root / "text_to_3d.py"), "--prompt=" + prompt,
               "--seed", str(seed), "--steps", str(steps), "--guidance-scale", str(guidance),
               "--device", device, "--output-dir", str(folder)]
    with log.open("w", encoding="utf-8") as f:
        result = subprocess.run(command, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 6000))
            tail = f.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Shap-E failed (exit {result.returncode}). Log: {log}\n{tail}")
    required = ["mesh.obj", "mesh.glb", "mesh_quality.json", "mesh_diagnostics.ply",
                "mesh_diagnostics.glb", "generation.json"]
    if not all((folder / n).is_file() and (folder / n).stat().st_size for n in required):
        raise RuntimeError(f"Shap-E did not produce all expected outputs. Log: {log}")
    report = json.loads((folder / "mesh_quality.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "generation.json").read_text(encoding="utf-8"))
    return folder, {**meta, **{k: v for k, v in report.items() if k != "regions"}}
