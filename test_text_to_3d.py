"""CPU-only tests for the Phase 2 CLI and isolated worker bridge."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from text_to_3d import validate
from text_job import run_text_job

ROOT = Path(__file__).resolve().parent


class TextValidationTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate("  a horse  ", 42, 32, 15, "auto"), "a horse")

    def test_invalid_inputs(self):
        for args in [("", 42, 32, 15, "auto"), ("x", -1, 32, 15, "auto"),
                     ("x", 42, 0, 15, "auto"), ("x", 42, 32, float("nan"), "auto"),
                     ("x", 42, 32, 15, "bad"), ("x", 42.2, 32, 15, "cpu")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate(*args)

    def test_help_no_ml_dependencies(self):
        result = subprocess.run([sys.executable, str(ROOT / "text_to_3d.py"), "--help"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--prompt", result.stdout)


class WorkerTests(unittest.TestCase):
    def test_job_bridge(self):
        # A synthetic subprocess isolates contract testing from real model downloads.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "text_to_3d.py").write_text(
                """
import argparse, json
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('prompt','seed','steps','guidance-scale','device','output-dir'):
    p.add_argument('--'+key)
a=p.parse_args()
out=Path(a.output_dir)
for name in ('mesh.obj','mesh.glb','mesh_diagnostics.ply','mesh_diagnostics.glb'):
    (out/name).write_bytes(b'synthetic placeholder')
(out/'mesh_quality.json').write_text(json.dumps({'boundary_edges':3,'regions':[]}))
(out/'generation.json').write_text(json.dumps({'prompt':a.prompt,'seed':int(a.seed)}))
""", encoding="utf-8")
            prompt = "-a horse with spaces & quotes '"
            folder, summary = run_text_job(prompt, 42, 32, 15, "cpu", root=root,
                                           interpreter=sys.executable)
            self.assertEqual(summary["prompt"], prompt)
            self.assertEqual(summary["seed"], 42)
            self.assertEqual(summary["boundary_edges"], 3)
            self.assertNotIn("regions", summary)
            self.assertTrue((folder / "generation.log").exists())
            other, _ = run_text_job("other", 43, 32, 15, "cpu", root=root,
                                    interpreter=sys.executable)
            self.assertNotEqual(folder, other)

    def test_failed_worker_reports_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "text_to_3d.py").write_text("raise RuntimeError('synthetic failure')", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                run_text_job("horse", 1, 32, 15, "cpu", root=root, interpreter=sys.executable)

    def test_missing_outputs_is_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "text_to_3d.py").write_text("print('done')", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "expected outputs"):
                run_text_job("horse", 1, 32, 15, "cpu", root=root, interpreter=sys.executable)


if __name__ == "__main__":
    unittest.main()
