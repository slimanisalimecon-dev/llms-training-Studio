import json
import tempfile
import unittest
from pathlib import Path

from audit_training import audit_directory_or_files
from train import build_manifest, validate_jsonl_dataset
from validate_pipeline import validate_notebook, validate_python_file

WORKER_DIR = Path(__file__).parent


class TestUnslothWorker(unittest.TestCase):
    def test_worker_scripts_parse_cleanly(self):
        for name in ("train.py", "export.py", "inference.py", "validate_pipeline.py", "audit_training.py"):
            errs = validate_python_file(WORKER_DIR / name)
            self.assertEqual(errs, [], f"Syntax errors in {name}: {errs}")

    def test_dataset_validation_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_file = Path(tmp) / "valid.jsonl"
            valid_file.write_text(
                '{"instruction":"Explain inflation","input":"","output":"Rise in general price level."}\n'
                '{"instruction":"Define GDP","input":"","output":"Total output value."}\n',
                encoding="utf-8",
            )
            res = validate_jsonl_dataset(valid_file)
            self.assertTrue(res["valid"])
            self.assertEqual(res["rows"], 2)

            bad_file = Path(tmp) / "bad.jsonl"
            bad_file.write_text('{"instruction":"ok"}\n{broken\n', encoding="utf-8")
            res2 = validate_jsonl_dataset(bad_file)
            self.assertFalse(res2["valid"])
            self.assertEqual(res2["invalid_lines"], 1)

    def test_manifest_builder_computes_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            adapter = out / "lora_adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            manifest = build_manifest(
                config={"baseModelId": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "method": "QLoRA", "loraRank": 16},
                output_dir=out,
                train_loss=0.812,
                global_step=60,
                gpu_name="Tesla T4",
            )
            self.assertEqual(manifest["provenance"], "Imported Real Artifact")
            self.assertEqual(manifest["global_step"], 60)
            entry = manifest["artifact_files"]["lora_adapter/adapter_config.json"]
            self.assertEqual(len(entry["sha256"]), 64)

    def test_notebook_validator_accepts_nbformat_v4(self):
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = Path(tmp) / "sample.ipynb"
            nb = {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [
                    {"cell_type": "markdown", "source": ["# Header\n"]},
                    {"cell_type": "code", "source": ["!pip install unsloth\n", "x = 1 + 2\n", "print(x)\n"]},
                ],
            }
            nb_path.write_text(json.dumps(nb), encoding="utf-8")
            self.assertEqual(validate_notebook(nb_path), [])

    def test_training_auditor_rejects_linear_fake(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts = Path(tmp) / "trainer_state.json"
            ts.write_text(
                json.dumps(
                    {
                        "log_history": [
                            {"step": i * 10, "loss": 2.0 - 0.2 * i}
                            for i in range(6)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            res = audit_directory_or_files(trainer_state_path=ts)
            self.assertEqual(res["verdict"], "REJECTED_SUSPICIOUS_OR_FAKE")


if __name__ == "__main__":
    unittest.main()
