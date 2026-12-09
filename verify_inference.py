"""Check WAV inference against one previously evaluated recording, without training or tuning."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.inference import GenrePredictor, read_json, require
from src.integrity import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parent
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--model-dir', type=Path, default=project / 'artifacts' / 'final_model')
    parser.add_argument('--audio-dir', type=Path, default=project / 'Data' / 'genres_original')
    args = parser.parse_args()
    evaluation = args.run_dir / 'evaluation'
    summary = read_json(evaluation / 'evaluation_summary.json')
    predictor = GenrePredictor(args.model_dir)
    require(summary['status'] == 'evaluated' and file_sha256(args.model_dir / 'best_model.keras') ==
            summary['identity']['final_model_sha256'], 'Reference evaluation belongs to another model')
    for name in ['test_segments.csv', 'test_recordings.csv']:
        require(file_sha256(evaluation / name) == summary['fingerprints'][name], 'Invalid reference table: ' + name)
    segments = pd.read_csv(evaluation / 'test_segments.csv')
    recordings = pd.read_csv(evaluation / 'test_recordings.csv')
    # Deterministic reference; not selected according to prediction correctness.
    recording_id = sorted(recordings.recording_id.unique())[0]
    reference = segments[segments.recording_id.eq(recording_id)].sort_values('feature_index')
    rec = recordings[recordings.recording_id.eq(recording_id)]
    require(len(reference) == 10 and len(rec) == 1, 'Invalid reference recording')
    audio = args.audio_dir / recording_id
    result = predictor.predict(audio)
    columns = [f'prob_{i}' for i in range(len(predictor.classes))]
    expected = reference[columns].to_numpy()
    actual = np.asarray(result['segment_probabilities'])
    require(actual.shape == expected.shape, 'Reference segment count mismatch')
    # Small numerical differences are allowed for different inference batch shapes.
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(actual.mean(0), rec[columns].to_numpy()[0], rtol=1e-4, atol=1e-4)
    require(result['predicted_genre'] == predictor.classes[int(rec[columns].to_numpy()[0].argmax())], 'Reference prediction mismatch')
    print(f'Reference recording: {recording_id}')
    print(f'Predicted genre: {result["predicted_genre"]}')
    print(f'Maximum absolute probability difference: {np.max(np.abs(actual-expected)):.8g}')
    print('WAV inference consistency: PASSED (one previously evaluated recording; not a new performance estimate)')
    for name, seconds in result['timing_seconds'].items():
        print(f'{name}: {seconds:.3f} s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
