"""Publish the verified and independently evaluated final model without retraining."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from src.integrity import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'artifacts' / 'final_model')
    args = parser.parse_args()
    from src.inference import verify_bundle, read_json, require
    source = args.run_dir.resolve() / 'final_model'
    destination = args.output.resolve()
    meta = verify_bundle(source)
    summary_path = args.run_dir / 'evaluation' / 'evaluation_summary.json'
    summary = read_json(summary_path)
    require(summary['status'] == 'evaluated' and summary['selected_architecture'] == meta['architecture'], 'Evaluation does not match model')
    for path, key in [(source / 'best_model.keras', 'final_model_sha256'),
                      (source / 'model_metadata.json', 'model_metadata_sha256'),
                      (args.run_dir / 'model_selection.json', 'model_selection_sha256'),
                      (args.run_dir / 'experiment_config.json', 'experiment_config_sha256')]:
        require(file_sha256(path) == summary['identity'][key], f'Evaluation identity mismatch: {path.name}')
    for name, digest in summary['fingerprints'].items():
        require(Path(name).name == name and file_sha256(summary_path.parent / name) == digest, f'Evaluation artifact mismatch: {name}')
    require(not destination.exists(), f'Destination already exists: {destination}. Refusing to overwrite.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='model_export_', dir=destination.parent))
    try:
        for name in ['model_metadata.json', *meta['fingerprints']]:
            shutil.copy2(source / name, temporary / name)
        verify_bundle(temporary)
        require(file_sha256(temporary / 'model_metadata.json') == summary['identity']['model_metadata_sha256'], 'Copy mismatch')
        publication = {'source_experiment': args.run_dir.name, 'architecture': meta['architecture'],
                       'evaluation_summary_sha256': file_sha256(summary_path), 'evaluated_model_sha256': summary['identity']['final_model_sha256'],
                       'test_recordings': summary['test_recordings'], 'test_segments': summary['test_segments'], 'test_metrics': summary['metrics']}
        (temporary / 'publication.json').write_text(json.dumps(publication, indent=2, allow_nan=False), encoding='utf-8')
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f'Published {meta["architecture"]} ({meta["completed_epochs"]} epochs) at {destination}')
    print(f'Model size: {(destination / "best_model.keras").stat().st_size / 1024**2:.2f} MiB')
    print(f'Model SHA-256: {file_sha256(destination / "best_model.keras")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
