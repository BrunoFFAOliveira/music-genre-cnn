"""WAV inference using the frozen development-refit model and preprocessing."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import librosa
from .integrity import file_sha256
from .audio_processing import load_original_audio, standardize_audio
from .segmentation import create_segmented_waveform_view
from .features import extract_log_mel_spectrogram
from .normalization import apply_global_zscore

FINAL_FILES = {'best_model.keras', 'normalization_params.json', 'preprocessing_config.json',
               'class_mapping.json', 'training_config.json', 'model_selection.json',
               'training_history.csv', 'learning_curves.png'}


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_bundle(directory):
    """Check every original final-bundle fingerprint before loading the model."""
    directory = Path(directory)
    meta = read_json(directory / 'model_metadata.json')
    require(meta['status'] == 'trained' and meta['protocol'] == 'B', 'Not a published Protocol B refit')
    require(meta['completed_epochs'] == meta['planned_epochs'] > 0, 'Incomplete final refit')
    require(FINAL_FILES.issubset(meta['fingerprints']), 'Incomplete final-bundle manifest')
    for name, digest in meta['fingerprints'].items():
        require(Path(name).name == name, 'Invalid artifact name')
        require(file_sha256(directory / name) == digest, f'Artifact fingerprint mismatch: {name}')
    selection = read_json(directory / 'model_selection.json')
    require(selection['selected_architecture'] == meta['architecture'] and
            selection['final_epochs'] == meta['completed_epochs'], 'Model selection mismatch')
    return meta


class GenrePredictor:
    """Load a trusted local Keras bundle once and classify multiple WAV files."""

    def __init__(self, model_dir):
        start = perf_counter()
        self.model_dir = Path(model_dir).resolve()
        self.meta = verify_bundle(self.model_dir)
        self.config = read_json(self.model_dir / 'preprocessing_config.json')['preprocessing_config']
        self.normalization = read_json(self.model_dir / 'normalization_params.json')
        mapping = read_json(self.model_dir / 'class_mapping.json')
        self.classes = mapping['classes']
        self.shape = tuple(self.meta['input_shape'])
        require(len(self.classes) == len(set(self.classes)) == self.meta['num_classes'], 'Invalid class mapping')
        require(mapping['genre_to_class'] == {g: i for i, g in enumerate(self.classes)} and
                mapping['class_to_genre'] == {str(i): g for i, g in enumerate(self.classes)}, 'Class order mismatch')
        cfg = self.config
        require(cfg['segment_overlap'] == 0 and cfg['waveform_normalization'] is None and
                cfg['feature_normalization'] == 'global_zscore' and cfg['spectrogram_resize'] is None and
                cfg['dtype'] == 'float32' and cfg['mono'] and cfg['input_channels'] == 1,
                'Unsupported preprocessing configuration')
        self.segment_samples = round(cfg['sample_rate'] * cfg['segment_duration'])
        self.recording_samples = round(cfg['sample_rate'] * cfg['recording_duration'])
        require(self.segment_samples > 0 and self.recording_samples % self.segment_samples == 0,
                'Invalid segment configuration')
        params = self.normalization
        require(params['method'] == 'global_zscore' and params['fit_partition'] == 'development' and
                params['n_features'] == self.meta['training_segments'] and
                params['epsilon'] == cfg['normalization_epsilon'], 'Normalization provenance mismatch')
        # Validate numerical parameters with the same transformation used during training.
        apply_global_zscore(np.zeros((1,), dtype=np.float32), params)
        self.mel_basis = librosa.filters.mel(sr=cfg['sample_rate'], n_fft=cfg['n_fft'],
            n_mels=cfg['n_mels'], fmin=cfg['fmin'], fmax=cfg['fmax'], htk=cfg['htk'],
            norm=cfg['mel_norm'], dtype=np.float32)
        self.mel_basis.setflags(write=False)
        import tensorflow as tf
        tf.keras.mixed_precision.set_global_policy('float32')
        self.model = tf.keras.models.load_model(self.model_dir / 'best_model.keras', compile=False, safe_mode=True)
        require(tuple(self.model.input_shape[1:]) == self.shape and
                self.model.output_shape[-1] == len(self.classes) and
                self.model.count_params() == self.meta['parameters'], 'Loaded model shape/parameter mismatch')
        self.setup_seconds = perf_counter() - start

    def predict(self, audio_path):
        """Classify the first 30 seconds; for shorter audio omit fully synthetic segments."""
        start = perf_counter()
        path = Path(audio_path)
        require(path.is_file() and path.suffix.lower() == '.wav', 'Input must be an existing WAV file')
        waveform, sample_rate = load_original_audio(path)
        standardized, audio = standardize_audio(waveform, sample_rate, self.config)
        segments = create_segmented_waveform_view(standardized[None, :], self.segment_samples)
        # Keep a partial final segment with zero padding, but exclude entirely padded segments.
        real_samples = self.recording_samples - audio['padded_samples']
        count = (real_samples + self.segment_samples - 1) // self.segment_samples
        require(count > 0, 'No usable audio samples')
        prepared = np.stack([extract_log_mel_spectrogram(s, self.config, self.mel_basis) for s in segments[:count]])
        require(prepared.shape == (count, *self.shape), 'Unexpected feature shape')
        normalized = apply_global_zscore(prepared, self.normalization)
        prep_seconds = perf_counter() - start
        predict_start = perf_counter()
        probabilities = np.asarray(self.model(normalized, training=False).numpy())
        require(probabilities.shape == (count, len(self.classes)) and np.isfinite(probabilities).all() and
                (probabilities >= 0).all() and np.allclose(probabilities.sum(1), 1, atol=1e-5),
                'Invalid model probabilities')
        model_seconds = perf_counter() - predict_start
        mean = probabilities.mean(axis=0, dtype=np.float64)
        order = np.argsort(-mean, kind='stable')
        warnings = []
        if audio['trimmed_samples']:
            warnings.append('Only the first 30 seconds were classified; the remainder was excluded.')
        if audio['padded_samples']:
            warnings.append('Short input: fully zero-padded segments were excluded; the last partial segment was zero-padded if needed.')
        if real_samples < self.segment_samples:
            warnings.append('Input is shorter than one training segment (3 s); reliability is not established.')
        return {'input_file': str(path), 'architecture': self.meta['architecture'],
                'predicted_genre': self.classes[int(order[0])], 'top_probability': float(mean[order[0]]),
                'class_probabilities': {self.classes[int(i)]: float(mean[i]) for i in order},
                'class_order': self.classes, 'segment_probabilities': probabilities.tolist(),
                'segments_used': int(count), 'audio': audio,
                'analyzed_audio_seconds': real_samples / self.config['sample_rate'],
                'warnings': warnings,
                'timing_seconds': {'wav_preprocessing': prep_seconds, 'model_forward': model_seconds,
                                   'end_to_end': perf_counter() - start}}
