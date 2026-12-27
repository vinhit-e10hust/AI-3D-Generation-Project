# Phase 2 — Text-to-3D (Shap-E)

The existing TripoSR image-to-3D environment remains unchanged. Shap-E runs
in a separate Python process and environment; both paths use the existing
Mesh Inspector. This is local generation, not a hosted inference API.

## 1. Setup on Windows (PowerShell)

Run from the repository root. Do not install these requirements into your
working TripoSR `.venv`.

```powershell
py -3.12 -m venv .venv-shap-e
.\.venv-shap-e\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
```

Install PyTorch and torchvision in this new environment. For CPU-only smoke
testing:

```powershell
.\.venv-shap-e\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

For NVIDIA acceleration, instead use the compatible Windows/Pip/CUDA command
from https://pytorch.org/get-started/locally/; replace its pip invocation
with `.\.venv-shap-e\Scripts\python.exe -m pip`. Check the CUDA build of
your existing working TripoSR installation as a reference:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Use Git for Windows (needed for the pinned Shap-E source and its CLIP
dependency). Then:

```powershell
.\.venv-shap-e\Scripts\python.exe -m pip install -r requirements-text-to-3d.txt
.\.venv-shap-e\Scripts\python.exe -m pip check
.\.venv-shap-e\Scripts\python.exe text_to_3d.py --check
.\.venv-shap-e\Scripts\python.exe -m unittest test_text_to_3d test_mesh_inspector -v
```

NumPy is pinned to 1.26.4 for compatibility with the older geometry stack.
No changes to the original requirements.txt are required. The check command
does not download the model; successful imports are not proof of GPU inference.

## 2. Smoke test generation

```powershell
.\.venv-shap-e\Scripts\python.exe text_to_3d.py --prompt "A brown horse" --steps 16 --seed 42 --device auto --output-dir outputs/text_to_3d/horse_seed42
```

First inference downloads public Shap-E weights into `shap_e_model_cache/`.
CPU can be very slow. Use `--device cpu` to isolate GPU problems, and a fresh
output directory for every run. The 16-step run is a smoke test; use 64 steps
for the standard Shap-E evaluation configuration.

## 3. Gradio

```powershell
.\.venv\Scripts\python.exe gradio_app.py
```

Open the local address printed in the terminal. Expand **Text-to-3D (Shap-E)**,
enter an English prompt, select steps/seed/device and press **Generate and
inspect from prompt**. The app uses the new environment automatically. If
the environment is elsewhere, set `$env:SHAP_E_PYTHON` to its Python executable
before launching Gradio. Image and text jobs run sequentially to limit GPU
memory contention.

## 4. Outputs and evaluation

Each Gradio run creates its own `outputs/text_to_3d/<job-id>/` directory:

| File | Purpose |
|---|---|
| mesh.ply, mesh.obj, mesh.glb | Generated mesh (not repaired) |
| mesh_quality.json | Full topology report and boundary regions |
| mesh_diagnostics.ply, mesh_diagnostics.glb | Diagnostic vertex colors: red for boundary, orange for non-manifold, gray otherwise |
| generation.json | Prompt, seed, steps, device and timing metadata |
| generation.log | Worker stdout/stderr (Gradio jobs) |

Main evaluation metrics: boundary edges (incident to one triangle),
boundary edge ratio, boundary loops, non-manifold edges (incident to more
than two triangles), winding consistency, degenerate and duplicate faces.
A zero boundary count alone does not prove a valid solid: the inspector
does not currently certify absence of self-intersection or non-manifold
vertices. Boundary loops should not be equated with all possible defects.
The inspector welds coincident vertices on a diagnostic copy and never
repairs the original mesh.

Suggested controlled experiment: run 5 prompts (horse, chair, teapot,
robot, house) at 64 steps, guidance 15, and seeds 42, 43, 44. Record each
run's topology report and timings; report the proportion with zero boundary
edges, mean boundary edge ratio, and basic checks pass rate. Keep parameters
and hardware fixed. Assess prompt fidelity separately using rendered views.
MeshLab is optional for independent visual/topological verification.

## Reproducibility and limitations

Shap-E source is pinned to an upstream Git commit. PyTorch depends on the
local hardware; record its version. The local CLI validation and subprocess
contract tests are independent of model dependencies and GPU. Full model
inference, Gradio rendering and the combined mesh tests still need to be
verified on the target Windows setup.
