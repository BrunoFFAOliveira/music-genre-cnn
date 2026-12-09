"""Classify one WAV file using the published Compact CNN model bundle."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path, help='Path to a WAV file')
    parser.add_argument('--model-dir', type=Path, default=Path(__file__).resolve().parent / 'artifacts' / 'final_model')
    parser.add_argument('--repeat', type=int, default=1, help='Number of full WAV predictions, keeping the model loaded')
    parser.add_argument('--segments', action='store_true', help='Display the predicted genre for each segment')
    parser.add_argument('--json', action='store_true', help='Print structured probabilities and timings')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    try:
        start = perf_counter()
        from src.inference import GenrePredictor
        predictor = GenrePredictor(args.model_dir)
        setup = perf_counter() - start
        runs = [predictor.predict(args.audio) for _ in range(args.repeat)]
        result = runs[0]
        timings = [r['timing_seconds']['end_to_end'] for r in runs]
        result['benchmark'] = {'setup_seconds': setup, 'first_prediction_seconds': timings[0],
                               'all_prediction_seconds': timings,
                               'warm_median_seconds': median(timings[1:]) if len(timings) > 1 else None}
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(f"\nPredicted genre: {result['predicted_genre']}")
            print(f"Top softmax probability: {result['top_probability']:.4f} (not calibrated confidence)")
            print(f"Audio analyzed: {result['analyzed_audio_seconds']:.3f} s; segments: {result['segments_used']}")
            print('\nClass probabilities (mean across segments):')
            for genre, value in result['class_probabilities'].items():
                print(f'{genre:12s} {value:8.4f}')
            if args.segments:
                print('\nSegment predictions:')
                for i, row in enumerate(result['segment_probabilities']):
                    label = result['class_order'][max(range(len(row)), key=row.__getitem__)]
                    print(f'{i+1:2d}: {label:12s} {max(row):.4f}')
            for warning in result['warnings']:
                print('Note:', warning)
            print(f'\nModel setup (including imports): {setup:.3f} s')
            for name, seconds in result['timing_seconds'].items():
                print(f'{name}: {seconds:.3f} s')
            if args.repeat > 1:
                print(f"Warm end-to-end median ({args.repeat-1} repetitions): {result['benchmark']['warm_median_seconds']:.3f} s")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
        parser.exit(1, f'Prediction failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
