"""Validate the serialized package and construct read-only data pipelines."""
from dataclasses import dataclass
from pathlib import Path
from math import ceil
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from .integrity import file_sha256
from .normalization import apply_global_zscore, get_experimental_feature_indices

@dataclass
class TrainingData:
    project: Path
    manifest_path: Path
    manifest_hash: str
    manifest: dict
    features: np.ndarray
    targets: np.ndarray
    metadata: pd.DataFrame
    preprocessing: dict
    class_mapping: dict
    development: np.ndarray
    folds: list

    @property
    def input_shape(self):
        return tuple(self.features.shape[1:])

    @property
    def num_classes(self):
        return len(self.class_mapping['classes'])

    @property
    def epsilon(self):
        return self.preprocessing['preprocessing_config']['normalization_epsilon']


def load_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def validate_folds(metadata, targets, num_classes):
    """Use metadata only to inspect the reserved test membership."""
    test = metadata.protocol_b_partition.eq('test')
    dev = metadata.loc[metadata.protocol_b_partition.eq('development'), 'feature_index'].to_numpy(dtype=np.int64)
    if len(dev) + int(test.sum()) != len(metadata):
        raise ValueError('Invalid development/test membership')
    folds = []
    for i in range(1, 6):
        col = f'protocol_b_run_{i}'
        tr = get_experimental_feature_indices(metadata, col, 'train')
        va = get_experimental_feature_indices(metadata, col, 'validation')
        if np.intersect1d(tr, va).size or not np.array_equal(np.sort(np.r_[tr, va]), np.sort(dev)):
            raise ValueError(f'Invalid fold {i} coverage')
        if not metadata[col].eq('test').equals(test):
            raise ValueError('Reserved test membership changed')
        for group in ('recording_id', 'acoustic_group_id'):
            if not metadata.groupby(group)[col].nunique().le(1).all():
                raise ValueError(f'Group leakage in fold {i}: {group}')
        for idx in (tr, va):
            if not np.array_equal(np.unique(targets[idx]), np.arange(num_classes)):
                raise ValueError(f'Class coverage missing in fold {i}')
        folds.append((i, col, tr, va))
    if not np.array_equal(np.sort(np.concatenate([f[3] for f in folds])), np.sort(dev)):
        raise ValueError('Development observations must be validated exactly once')
    return dev, folds


def load_training_data(project):
    project = Path(project).resolve()
    manifest_path = project / 'Data/processed/dataset_manifest.json'
    manifest = load_json(manifest_path)
    digest = file_sha256(manifest_path)
    validation = manifest['validation']
    if not validation.get('ready_for_model_training') or not validation.get('independent_process_validation_completed'):
        raise ValueError('Dataset is not marked ready for training')
    report = subprocess.run([sys.executable, str(project/'src/validate_dataset.py'), str(project), str(manifest_path)],
                            cwd=project, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=180)
    if report.returncode:
        raise RuntimeError(f'Dataset validation failed: {report.stdout} {report.stderr}')
    result = json.loads(report.stdout)
    if not result['all_checks_passed'] or result['passed_checks'] != result['total_checks']:
        raise ValueError('Dataset validation failed')
    paths = {}
    for entry in manifest['artifacts']:
        if entry['required_for_validated_package']:
            p = (project / entry['relative_path']).resolve()
            if not p.is_relative_to(project) or not p.is_file():
                raise ValueError(f'Invalid artifact path: {p}')
            if entry['artifact'] in paths:
                raise ValueError('Duplicate artifact')
            paths[entry['artifact']] = p
    if len(paths) != 8:
        raise ValueError('Expected eight required artifacts')
    x = np.load(paths['log_mel_features'], mmap_mode='r', allow_pickle=False)
    y = np.load(paths['classification_targets'], mmap_mode='r', allow_pickle=False)
    meta = pd.read_csv(paths['training_metadata'], low_memory=False, keep_default_na=False,
                       na_values=[''], float_precision='round_trip')
    pre = load_json(paths['preprocessing_configuration'])
    mapping = load_json(paths['class_mapping'])
    if list(x.shape) != manifest['dataset']['feature_shape'] or x.dtype != np.float32 or y.dtype != np.int32:
        raise ValueError('Incompatible feature or target representation')
    if len(meta) != len(x) or y.shape != (len(x),) or not np.array_equal(meta.feature_index, np.arange(len(x))) or not np.array_equal(meta.class_id, y):
        raise ValueError('Feature/target/metadata alignment failure')
    if manifest['normalization']['stored_features_normalized'] or pre['preprocessing_config']['normalization_fit_scope'] != 'training_only':
        raise ValueError('Unexpected stored normalization')
    dev, folds = validate_folds(meta, y, len(mapping['classes']))
    if len(dev) != 8240 or len(x) != 9630:
        raise ValueError('Unexpected development or total dataset size')
    if file_sha256(manifest_path) != digest:
        raise ValueError('Manifest changed during loading')
    print(f"Dataset verified: {result['passed_checks']}/{result['total_checks']} checks; {len(dev)} development segments", flush=True)
    return TrainingData(project, manifest_path, digest, manifest, x, y, meta, pre, mapping, dev, folds)

def make_tf_dataset(
    feature_array,
    target_array,
    indices,
    normalization_parameters,
    batch_size,
    shuffle=False,
    seed=42,
):
    """Construct a batched dataset without copying all features."""

    import tensorflow as tf

    indices = np.asarray(indices, dtype=np.int64)

    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("Invalid dataset indices.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    rng = np.random.default_rng(seed)

    def batch_generator():

        # Generate a new training order for each iteration.
        order = indices.copy()

        if shuffle:
            rng.shuffle(order)

        for start in range(0, len(order), batch_size):

            batch_indices = order[start:start + batch_size]

            x_batch = apply_global_zscore(
                feature_array[batch_indices],
                normalization_parameters,
            )

            y_batch = np.asarray(
                target_array[batch_indices],
                dtype=np.int32,
            )

            yield x_batch, y_batch

    dataset = tf.data.Dataset.from_generator(
        batch_generator,
        output_signature=(
            tf.TensorSpec(
                shape=(None, *feature_array.shape[1:]),
                dtype=tf.float32,
            ),
            tf.TensorSpec(
                shape=(None,),
                dtype=tf.int32,
            ),
        ),
    )

    dataset = dataset.apply(
        tf.data.experimental.assert_cardinality(
            ceil(len(indices) / batch_size)
        )
    )

    # Restrict auxiliary dataset threads and memory usage.
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    options.experimental_deterministic = True

    dataset = dataset.with_options(options)

    return dataset.prefetch(1)
