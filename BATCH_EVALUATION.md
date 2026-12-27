# Phase 3 — Batch Evaluation and offline report

This extends Phase 2 without installing new requirements or modifying the
working TripoSR/Gradio environment. Run in the existing .venv-shap-e on Windows.
Prerequisite: a successful single-prompt Shap-E CUDA generation.

## 1. Verify and test

Stop Gradio before the benchmark so another generation job cannot contend for GPU.

```powershell
.\.venv-shap-e\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv-shap-e\Scripts\python.exe -m unittest test_batch_evaluation test_text_to_3d test_mesh_inspector -v
```

## 2. Smoke test two prompts, one seed, 16 steps

From the repository root:

```powershell
.\.venv-shap-e\Scripts\python.exe batch_evaluation.py --prompts prompts.csv --limit 2 --seeds 42 --steps 16 --device cuda --output-dir outputs/batch/smoke_cuda
```

If the directory already exists, use a new name. Inspect:

```powershell
Import-Csv outputs/batch/smoke_cuda/results.csv | Format-Table prompt_id,seed,device,status,boundary_edges,boundary_loops,basic_checks_pass
Get-Content outputs/batch/smoke_cuda/run.json
```

## 3. Standard experiment (36 meshes)

```powershell
.\.venv-shap-e\Scripts\python.exe batch_evaluation.py --prompts prompts.csv --seeds 42 43 44 --steps 64 --guidance-scale 15 --device cuda --output-dir outputs/batch/eval_64_cuda
```

The CSV includes 12 prompts (4 per complexity group). These complexity
labels are a qualitative choice, not independently measured complexity.
The batch first loads text300M once, samples all latents and keeps them in
host memory, releases text300M, then loads the transmitter once and decodes
each latent. It does not keep both models in VRAM. Jobs are serial; each
seed is reset before sampling. Results need not be bitwise reproducible
across PyTorch versions, hardware, or the original single CLI.

A fresh output directory is required; results are updated atomically after
each job. Job failures are recorded, not treated as zero defects. Shared model
loading failures stop the batch. Partial rows remain for analysis when
interrupted, but resuming an interrupted batch is not implemented.
The limit is 200 jobs per batch to bound host memory (split larger studies).
Use --device cpu deliberately if needed, not as a silent fallback.

## 4. Generate the offline dashboard

```powershell
.\.venv-shap-e\Scripts\python.exe compare_models.py --inputs outputs/batch/eval_64_cuda/results.csv --output-dir outputs/batch/report_64
Start-Process outputs/batch/report_64/report.html
```

For the smoke test replace both directory names with `smoke_cuda` and
`report_smoke`, respectively. This report has no additional dependencies. To
compare two conditions, generate a second batch with the same prompts,
same seeds, same device and a changed steps value (e.g. 32) into a different
directory, then pass both CSV paths after --inputs. Each run/configuration
is reported separately; the tool does not claim statistical significance.

## 5. Outputs

- run.json: actual device, torch/CUDA version, shared model load times, wall
  time, settings and success/failure/incomplete job counts.
- results.csv: one row per prompt and seed, topology metrics, statuses and
  job timing; failed metrics are blank or partial and excluded from summaries.
- meshes/<prompt_id>/seed_<seed>/: original OBJ/PLY/GLB, diagnostic PLY/GLB,
  mesh_quality.json and generation.json.
- errors.log: traceback for individual failed jobs, if any.
- summary.csv, summary.json, report.html: grouped by configuration, complexity
  and prompt. Open HTML locally, or import CSV into Excel.

Report the completion rate separately from the zero-boundary and basic
topology pass rates. All topology rates are conditional on successful jobs;
if none succeed, the result is N/A rather than zero. Mean boundary ratio is
the unweighted mean of per-mesh ratios. Generation time is sampling plus
decoding (including latent transfers), and excludes shared model
initialization. Active time also includes export and inspection. The
batch wall time includes initialization and progress overhead.

Mesh Inspector uses welded geometry and flags boundary edges, non-manifold
edges, degenerate/duplicate faces, and winding. No automatic repair is
performed. It does not certify absence of self-intersection, full
manifoldness, semantic fidelity or printability. The dashboard is for
topology, not a text-to-3D quality score.

## Verification

Synthetic tests exercise job scheduling, exactly-once model loading, error
handling, metrics aggregation and report generation. Real Shap-E inference
and regression testing of exported geometry require the target GPU machine.
