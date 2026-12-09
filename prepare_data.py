"""Rebuild the validated musical-audio training package from original WAV files.

The existing processed package is retained as a backup. A new package is only
accepted after independent validation and, when available, comparison against
the preceding validated package. No model training is performed here.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter

PROJECT_DIR = Path(__file__).resolve().parent


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
    temporary.replace(path)


def validate_package(project):
    """Validate the finalized dataset in a clean Python process."""
    manifest_path = project / "Data/processed/dataset_manifest.json"
    manifest = load_json(manifest_path)
    status = manifest["validation"]
    if not status.get("ready_for_model_training") or not status.get("independent_process_validation_completed"):
        raise RuntimeError("The dataset is not marked ready for training.")
    process = subprocess.run(
        [sys.executable, str(project / "src/validate_dataset.py"), str(project), str(manifest_path)],
        cwd=project, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    if process.returncode != 0:
        raise RuntimeError(f"Independent validation failed.\n{process.stdout}\n{process.stderr}")
    report = json.loads(process.stdout)
    if not report["all_checks_passed"] or report["passed_checks"] != report["total_checks"]:
        raise RuntimeError("Independent validation did not pass all checks.")
    # Also verify optional preprocessing artifacts against the finalized manifest.
    for artifact in manifest["artifacts"]:
        relative = Path(artifact["relative_path"])
        path = (project / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(project.resolve()) or not path.is_file():
            raise RuntimeError(f"Invalid or missing registered artifact: {relative}")
        if path.stat().st_size != artifact["size_bytes"] or sha256(path) != artifact["sha256"]:
            raise RuntimeError(f"Artifact fingerprint mismatch: {relative}")
    print(f"Independent checks: {report['passed_checks']}/{report['total_checks']}; "
          f"registered artifact fingerprints: {len(manifest['artifacts'])}/{len(manifest['artifacts'])}", flush=True)
    return manifest, report


# Compare model inputs, targets and all experimental assignments rather than
# timestamps, execution durations or the manifest hash itself.
KEY_COLUMNS = (
    "feature_index", "segment_id", "segment_index", "waveform_index", "recording_id",
    "acoustic_group_id", "genre", "class_id", "start_sample", "end_sample",
    "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
    "fallback_partition", "benchmark_eligible",
    *(f"protocol_a_run_{i}" for i in range(1, 6)),
    *(f"protocol_b_run_{i}" for i in range(1, 6)),
)


def partition_signature(path):
    """Read the metadata fields that define sample identity and evaluation roles."""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(KEY_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"Missing comparison columns: {sorted(missing)}")
        rows = [tuple(row[k] for k in KEY_COLUMNS) for row in reader]
    return sorted(rows, key=lambda row: int(row[0]))


def compare_packages(old_dir, new_dir):
    """Require exact model inputs, targets, sample identities and assignments."""
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    old_manifest = load_json(old_dir / "dataset_manifest.json")
    new_manifest = load_json(new_dir / "dataset_manifest.json")
    checks = {}
    for filename in ("preprocessed_audio.npy", "log_mel_features.npy", "labels.npy"):
        old_digest = sha256(old_dir / filename)
        new_digest = sha256(new_dir / filename)
        checks[f"{filename}_identical"] = old_digest == new_digest
    checks["dataset_dimensions_and_class_order_identical"] = old_manifest["dataset"] == new_manifest["dataset"]
    checks["segment_identities_and_partition_assignments_identical"] = (
        partition_signature(old_dir / "training_metadata.csv")
        == partition_signature(new_dir / "training_metadata.csv")
    )
    old_config = load_json(old_dir / "preprocessing_config.json")
    new_config = load_json(new_dir / "preprocessing_config.json")
    for key in ("preprocessing_config", "derived_config"):
        checks[f"{key}_identical"] = old_config[key] == new_config[key]
    checks["class_mapping_identical"] = (
        load_json(old_dir / "class_mapping.json") == load_json(new_dir / "class_mapping.json")
    )
    return checks


def run_worker(project, report_dir):
    """Use a separate process to release every memory map before publication."""
    env = os.environ.copy()
    env.update({"MUSIC_PREPARATION_REPORT_DIR": str(report_dir),
                "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})
    command = [sys.executable, "-u", "-m", "src.preprocessing_pipeline"]
    with (report_dir / "preparation.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=project, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            code = child.wait()
        except BaseException:
            # Never restore directories while a worker may still be writing.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            child.stdout.close()
    if code != 0:
        raise RuntimeError(f"Preprocessing worker failed (return code {code}). See {report_dir / 'preparation.log'}")


def rebuild(project):
    project = Path(project).resolve()
    data = project / "Data"
    original_audio = data / "genres_original"
    processed = data / "processed"
    required = [project / "src" / name for name in (
        "preprocessing_pipeline.py", "audio_io.py", "audio_processing.py", "segmentation.py",
        "features.py", "normalization.py", "integrity.py", "validate_dataset.py", "__init__.py")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing preprocessing modules: {missing}")
    if not original_audio.is_dir() or not any(original_audio.rglob("*.wav")):
        raise FileNotFoundError(f"No WAV files found under {original_audio}")
    # Preserve the old directory and keep enough space for the new package.
    free_gib = shutil.disk_usage(data).free / 1024**3
    print(f"Available disk space: {free_gib:.2f} GiB", flush=True)
    if free_gib < 4:
        raise RuntimeError("At least 4 GiB of free disk space is required for a separate rebuild.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    report_dir = data / "preparation_runs" / stamp
    backup = data / f"processed_backup_{stamp}"
    failed = data / f"processed_failed_{stamp}"
    lock = data / ".prepare_data.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"Preparation lock exists: {lock}. Check whether a previous run is still active.") from error
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    moved_old = False
    build_started = False
    start = perf_counter()
    summary = {"status": "started", "run_id": stamp, "previous_package_backup": None,
               "comparison_checks": None, "models_trained": False}
    try:
        report_dir.mkdir(parents=True, exist_ok=False)
        if processed.exists():
            if not processed.is_dir() or processed.is_symlink():
                raise RuntimeError("Expected an ordinary Data/processed directory.")
            if (processed / "dataset_manifest.json").exists():
                print("Validating the existing package before rebuilding.", flush=True)
                old_manifest, _ = validate_package(project)
                summary["previous_manifest_sha256"] = sha256(processed / "dataset_manifest.json")
            else:
                old_manifest = None
                print("Existing directory has no manifest; preserving it without an equivalence claim.", flush=True)
            # Windows will refuse this operation if a notebook still maps a file.
            processed.rename(backup)
            moved_old = True
            summary["previous_package_backup"] = str(backup.relative_to(project))
            print(f"Previous dataset retained at: {backup}", flush=True)
        else:
            old_manifest = None
        build_started = True
        run_worker(project, report_dir)
        print("\nVerifying the reconstructed package in an independent process.", flush=True)
        manifest, validation = validate_package(project)
        if old_manifest is not None:
            checks = compare_packages(backup, processed)
            summary["comparison_checks"] = checks
            for key, passed in checks.items():
                print(f"{key}: {passed}", flush=True)
            if not all(checks.values()):
                raise RuntimeError("Rebuilt package differs from the previous validated package. Both will be preserved for review.")
        summary.update({"status": "passed", "manifest_sha256": sha256(processed / "dataset_manifest.json"),
                        "dataset": manifest["dataset"], "independent_checks_passed": validation["passed_checks"],
                        "independent_checks_total": validation["total_checks"], "elapsed_seconds": perf_counter() - start})
        save_json(report_dir / "rebuild_report.json", summary)
        print("\nPREPARATION PASSED. No models trained.", flush=True)
        print(f"Manifest: {processed / 'dataset_manifest.json'}", flush=True)
        print(f"Report: {report_dir / 'rebuild_report.json'}", flush=True)
        if moved_old:
            print(f"Backup preserved: {backup}", flush=True)
        return summary
    except BaseException as error:
        summary.update({"status": "failed", "error": f"{type(error).__name__}: {error}",
                        "elapsed_seconds": perf_counter() - start})
        # Preserve a partial or non-equivalent new package and restore the old one.
        try:
            if build_started and processed.exists():
                processed.rename(failed)
                summary["failed_package"] = str(failed.relative_to(project))
            if moved_old:
                backup.rename(processed)
                summary["previous_package_restored"] = True
                print(f"Previous package restored to: {processed}", flush=True)
        except Exception as restore_error:
            summary["rollback_error"] = str(restore_error)
            print(f"ROLLBACK FAILED: {restore_error}. Do not train. Inspect {processed}, {backup}, and {failed}.", file=sys.stderr, flush=True)
        if report_dir.is_dir():
            save_json(report_dir / "rebuild_report.json", summary)
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rebuild", action="store_true", help="Rebuild from the original WAVs, retaining the previous package.")
    mode.add_argument("--check-only", action="store_true", help="Validate the existing full preprocessing package without rebuilding it.")
    args = parser.parse_args()
    if args.check_only:
        validate_package(PROJECT_DIR)
        print("PREPARATION CHECK PASSED. No data modified or models trained.")
    else:
        rebuild(PROJECT_DIR)


if __name__ == "__main__":
    main()
