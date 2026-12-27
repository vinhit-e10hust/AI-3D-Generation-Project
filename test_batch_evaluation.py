import csv
import json
from pathlib import Path
import tempfile
import unittest

from batch_evaluation import METRICS, read_prompts, run_batch
from compare_models import read_results, build_summary
from evaluation_dashboard import render_dashboard

PROMPTS = [
    {"prompt_id": "horse", "category": "complex", "prompt": "A brown horse"},
    {"prompt_id": "ball", "category": "simple", "prompt": "A red ball"},
]

class FakeBackend:
    device = "cpu"
    info = {"torch": "synthetic"}
    def __init__(self, device):
        self.events = []
    def load_sampler(self):
        self.events.append("load_sampler")
    def sample(self, row):
        self.events.append("sample")
        return row["prompt_id"], row["seed"]
    def release_sampler(self):
        self.events.append("release_sampler")
    def load_decoder(self):
        self.events.append("load_decoder")
    def decode(self, latent):
        self.events.append("decode")
        return latent
    def close(self):
        self.events.append("close")

def fake_export(raw, out):
    # Synthetic report, not a real mesh or measured model performance.
    boundary = 3 if raw[0] == "horse" else 0
    report = dict.fromkeys(METRICS, 0)
    report.update(vertices=10, faces=10, edges=20, boundary_edges=boundary,
                  boundary_edge_ratio=boundary/20, edge_closed=not boundary,
                  basic_checks_pass=not boundary)
    (out / "mesh_quality.json").write_text(json.dumps(report))
    return report, 0.01

class BatchTests(unittest.TestCase):
    def test_reuse_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            backend = FakeBackend("cpu")
            rows = run_batch(PROMPTS, [42, 43], 16, 15, "cpu", out,
                             lambda _: backend, fake_export)
            self.assertEqual(backend.events, ["load_sampler"] + ["sample"]*4
                             + ["release_sampler", "load_decoder"] + ["decode"]*4 + ["close"])
            self.assertEqual([r["status"] for r in rows], ["ok"]*4)
            config = json.loads((out / "run.json").read_text())
            self.assertEqual(config["ok_jobs"], 4)
            data = build_summary([out / "results.csv"])
            overall = data[0]
            self.assertEqual(overall["zero_boundary_pct"], 50)
            self.assertEqual(overall["basic_pass_pct"], 50)
            self.assertAlmostEqual(overall["mean_boundary_ratio_pct"], 7.5)
            self.assertIn("50.00%", render_dashboard(data))
            self.assertTrue((out/"meshes"/"horse"/"seed_42"/"generation.json").exists())
            with self.assertRaises(FileExistsError):
                run_batch(PROMPTS, [42], 16, 15, "cpu", out,
                          lambda _: backend, fake_export)

    def test_job_failures_not_success(self):
        class Failure(FakeBackend):
            def sample(self, row):
                if row["prompt_id"] == "horse":
                    raise RuntimeError("synthetic sample failure")
                return super().sample(row)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            run_batch(PROMPTS, [42], 16, 15, "cpu", out, Failure, fake_export)
            summary = build_summary([out/"results.csv"])[0]
            self.assertEqual(summary["successful"], 1)
            self.assertEqual(summary["failed"], 1)
            self.assertEqual(summary["completion_pct"], 50)
            self.assertEqual(summary["zero_boundary_pct"], 100)
            failed = read_results(out/"results.csv")[0]
            self.assertEqual(failed["boundary_edges"], "")
            self.assertTrue((out/"errors.log").exists())

    def test_all_fail_metrics_na(self):
        class Failure(FakeBackend):
            def decode(self, latent):
                raise RuntimeError("synthetic decode failure")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            run_batch(PROMPTS, [42], 16, 15, "cpu", out, Failure, fake_export)
            summary = build_summary([out/"results.csv"])[0]
            self.assertIsNone(summary["zero_boundary_pct"])
            self.assertEqual(summary["failed"], 2)

    def test_shared_load_failure_preserves_results(self):
        class Failure(FakeBackend):
            def load_decoder(self):
                raise RuntimeError("synthetic decoder load failure")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            with self.assertRaisesRegex(RuntimeError, "load failure"):
                run_batch(PROMPTS, [42], 16, 15, "cpu", out, Failure, fake_export)
            config = json.loads((out/"run.json").read_text())
            self.assertEqual(config["status"], "failed")
            self.assertEqual(config["incomplete_jobs"], 2)
            self.assertEqual(build_summary([out/"results.csv"])[0]["incomplete"], 2)

    def test_csv_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.csv"
            path.write_text("prompt_id,category,prompt\na,simple,A ball\nA,medium,A horse\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_prompts(path)
            path.write_text("prompt_id,category,prompt\n../bad,simple,A ball\n")
            with self.assertRaisesRegex(ValueError, "Invalid prompt_id"):
                read_prompts(path)
        self.assertEqual(len(read_prompts(Path(__file__).parent/"prompts.csv")), 12)

    def test_duplicate_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_batch(PROMPTS, [42,42], 16, 15, "cpu", Path(tmp)/"out",
                          FakeBackend, fake_export)

if __name__ == "__main__":
    unittest.main()
