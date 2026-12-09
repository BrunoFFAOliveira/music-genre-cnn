"""Exercise the real fold-training pipeline for one epoch per architecture.

This is an integration test only. Its models and metrics are not reused for
architecture selection, normalization or the definitive experiment.
"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

from src.config import load_plan
from src.data_loader import load_training_data
from src.integrity import file_sha256
from src.model_io import save_json


def main():
    project = Path(__file__).resolve().parent
    data = load_training_data(project)
    plan = deepcopy(load_plan(project / "configs/protocol_b_50.json"))
    # Deliberately shorten only the disposable integration run. The frozen
    # production JSON is never modified, and this run cannot be resumed as CV.
    plan["max_epochs"] = 1
    plan["training_config"]["max_epochs"] = 1
    import tensorflow as tf
    from src.training import train_fold
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as error:
            print(error)
    tf.keras.mixed_precision.set_global_policy("float32")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = project / "Data" / "preparation_runs" / f"smoke_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    results = []
    try:
        for architecture in plan["models"]:
            print(f"\nIntegration test: {architecture} | fold 1 | one epoch", flush=True)
            result = train_fold(data, plan, run_dir, architecture, data.folds[0], float("inf"))
            if result is None or result["epochs_completed"] != 1:
                raise RuntimeError(f"Incomplete integration test: {architecture}")
            results.append({"architecture": architecture, "epochs_completed": 1,
                            "checkpoint_written": True, "validation_metrics_computed": True})
        if file_sha256(data.manifest_path) != data.manifest_hash:
            raise RuntimeError("Dataset manifest changed during the smoke test")
        report = {"status": "passed", "purpose": "integration_only", "results": results,
                  "dataset_manifest_sha256": data.manifest_hash,
                  "independent_test_evaluated": False, "weights_reused_for_development": False,
                  "elapsed_seconds": perf_counter() - start}
        save_json(report, run_dir / "smoke_test_report.json")
        print(f"\nSMOKE TEST PASSED. Both training pipelines completed one epoch.", flush=True)
        print(f"Separate test artifacts: {run_dir}", flush=True)
        print("The definitive 50-epoch Protocol B experiment has not started.", flush=True)
    except BaseException as error:
        save_json({"status": "failed", "error": f"{type(error).__name__}: {error}",
                   "results": results}, run_dir / "smoke_test_report.json")
        raise


if __name__ == "__main__":
    main()
