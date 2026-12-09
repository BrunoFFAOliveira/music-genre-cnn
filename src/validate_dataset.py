import sys
import os
import json
import hashlib

from pathlib import Path
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

validation_start = perf_counter()

checks = []
fingerprint_records = []
partition_records = []

def register_check(name, passed, details=""):
    """Register an independent validation condition."""
    checks.append({'Validation check': name, 'Passed': bool(passed), 'Details': str(details)})

def require(condition, message):
    """Stop validation when an essential condition fails."""
    if not condition:
        raise RuntimeError(message)

def load_json(path):
    """Load a UTF-8 encoded JSON artifact."""
    with Path(path).open('r', encoding='utf-8') as file:
        return json.load(file)

def calculate_sha256(path):
    """Calculate a SHA-256 fingerprint in bounded chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

# Load the manifest using only command-line arguments.

project_root = Path(sys.argv[1]).resolve()

manifest_path = Path(sys.argv[2]).resolve()

require(manifest_path.is_file(), 'Dataset manifest does not exist.')

manifest = load_json(manifest_path)

dataset = manifest["dataset"]

register_check('Dataset manifest loaded independently', True)

register_check('Supported manifest schema', manifest['manifest_schema_version'] == '1.0')

register_check('Supported dataset version', manifest['dataset_version'] == '1.0.0')

register_check('Project-relative path reference', manifest['path_reference'] == 'project_root')

register_check('Expected fingerprint algorithm', manifest['fingerprint_algorithm'] == 'sha256')

# Resolve and verify the portable training package.

training_artifacts = [ artifact for artifact in manifest["artifacts"]
    if artifact["required_for_validated_package"] ]

register_check( "Expected number of required training artifacts", len(training_artifacts) == 8,
    len(training_artifacts), )

registered_paths = [artifact['relative_path'] for artifact in manifest['artifacts']]

register_check('Unique registered artifact paths', len(registered_paths) == len(set(registered_paths)))

artifact_paths = {}

for artifact in training_artifacts:
    relative_path = Path(artifact['relative_path'])
    resolved_path = (project_root / relative_path).resolve()
    safe_path = ( not relative_path.is_absolute() and resolved_path.is_relative_to(project_root) )
    require(safe_path, f'Unsafe artifact path: {relative_path}')
    require(resolved_path.is_file(), f'Missing required artifact: {resolved_path}')
    require(artifact['artifact'] not in artifact_paths, 'Duplicate required artifact identifier.')
    artifact_paths[artifact['artifact']] = resolved_path
    initial_stat = resolved_path.stat()
    observed_sha256 = calculate_sha256(resolved_path)
    final_stat = resolved_path.stat()
    fingerprint_matches = ( observed_sha256 == artifact["sha256"] )
    size_matches = ( final_stat.st_size == artifact["size_bytes"] )
    unchanged_during_hashing = (
        initial_stat.st_size == final_stat.st_size and initial_stat.st_mtime_ns == final_stat.st_mtime_ns )
    fingerprint_records.append({ "artifact": artifact["artifact"], "fingerprint_matches": fingerprint_matches,
        "size_matches": size_matches, "unchanged_during_hashing": ( unchanged_during_hashing ), })

register_check('All required artifact paths are safe', True)

register_check('All required artifacts exist', len(artifact_paths) == 8)

register_check( "All required artifact fingerprints match",
    all((row['fingerprint_matches'] for row in fingerprint_records)), )

register_check('All required artifact sizes match', all((row['size_matches'] for row in fingerprint_records)))

register_check( "Required artifacts unchanged during hashing",
    all((row['unchanged_during_hashing'] for row in fingerprint_records)), )

require( all( row['fingerprint_matches'] and row['size_matches'] and row['unchanged_during_hashing']
        for row in fingerprint_records ), "Required artifact integrity verification failed.", )

# Load numerical artifacts in read-only mode.

features = np.load(artifact_paths['log_mel_features'], mmap_mode='r', allow_pickle=False)

targets = np.load(artifact_paths['classification_targets'], mmap_mode='r', allow_pickle=False)

metadata = pd.read_csv( artifact_paths["training_metadata"], encoding="utf-8", low_memory=False,
    float_precision="round_trip", keep_default_na=False, na_values=[""], )

recordings = pd.read_csv( artifact_paths["recording_metadata"], encoding="utf-8", low_memory=False,
    float_precision="round_trip", keep_default_na=False, na_values=[""], )

class_mapping = load_json(artifact_paths['class_mapping'])

preprocessing_document = load_json(artifact_paths['preprocessing_configuration'])

evaluation_document = load_json(artifact_paths['evaluation_configuration'])

validation_document = load_json(artifact_paths['dataset_validation_summary'])

preprocessing = preprocessing_document['preprocessing_config']

evaluation = evaluation_document['evaluation_config']

expected_classes = set(range(dataset['num_classes']))

expected_roles = {'train', 'validation', 'test'}

partition_columns = manifest['evaluation']['candidate_partition_columns']

# Structural and numerical validation.

register_check( "Feature shape matches manifest", list(features.shape) == dataset["feature_shape"],
    features.shape, )

register_check( "Feature dtype matches manifest", str(features.dtype) == dataset["feature_dtype"],
    features.dtype, )

register_check( "Features use read-only memory mapping",
    isinstance(features, np.memmap) and (not features.flags.writeable), )

register_check('Target shape matches manifest', list(targets.shape) == dataset['target_shape'], targets.shape)

register_check('Target dtype matches manifest', str(targets.dtype) == dataset['target_dtype'], targets.dtype)

register_check( "Targets use read-only memory mapping",
    isinstance(targets, np.memmap) and (not targets.flags.writeable), )

register_check( "Feature, target and metadata counts agree",
    len(features) == len(targets) == len(metadata) == dataset['segments'], )

register_check( "Training metadata shape matches manifest",
    list(metadata.shape) == dataset['training_metadata_shape'], )

register_check( "Recording metadata shape matches manifest",
    list(recordings.shape) == dataset['recording_metadata_shape'], )

# Inspect the complete feature collection in bounded
# batches without calculating normalization statistics.

nonfinite_values = 0

inspected_feature_values = 0

for start in range(0, len(features), 64):
    batch = features[start:start + 64]
    nonfinite_values += int(np.count_nonzero(~np.isfinite(batch)))
    inspected_feature_values += batch.size

register_check('All feature values are finite', nonfinite_values == 0, nonfinite_values)

register_check( "Complete numerical feature collection inspected", inspected_feature_values == features.size,
    inspected_feature_values, )

register_check('All expected numerical classes represented', set(np.unique(targets)) == expected_classes)

# Metadata and class mapping validation.

essential_columns = [ "feature_index", "segment_index", "segment_id", "recording_id", "acoustic_group_id",
    "genre", "class_id", "benchmark_eligible", "protocol_a_fold", "protocol_b_partition",
    "protocol_b_development_fold", *partition_columns, ]

require(set(essential_columns).issubset(metadata.columns), 'Essential training metadata columns are missing.')

register_check('All essential metadata columns available', True)

register_check('No missing essential metadata values', not metadata[essential_columns].isna().any().any())

register_check( "Feature indices are continuous and ordered",
    np.array_equal(metadata['feature_index'].to_numpy(), np.arange(len(features))), )

register_check( "Feature and segment indices agree",
    np.array_equal(metadata['feature_index'].to_numpy(), metadata['segment_index'].to_numpy()), )

register_check('Segment identifiers are unique', metadata['segment_id'].is_unique)

register_check('Recording identifiers are unique', recordings['recording_id'].is_unique)

register_check( "Expected recording membership preserved",
    metadata['recording_id'].nunique() == dataset['recordings']
    and set(metadata['recording_id']) == set(recordings['recording_id']), )

register_check( "Expected acoustic group count preserved",
    metadata['acoustic_group_id'].nunique() == dataset['acoustic_groups'], )

register_check( "Expected segment count per recording",
    metadata.groupby('recording_id').size().eq(dataset['segments_per_recording']).all(), )

register_check('Class vocabulary matches manifest', class_mapping['classes'] == dataset['classes'])

register_check( "Class mapping contains expected numerical classes",
    set(class_mapping['genre_to_class'].values()) == expected_classes, )

register_check( "Class mapping is bidirectionally consistent", all(
        class_mapping['class_to_genre'][str(class_id)] == genre for genre, class_id
        in class_mapping["genre_to_class"].items() ), )

reconstructed_targets = metadata['genre'].map(class_mapping['genre_to_class'])

require(not reconstructed_targets.isna().any(), 'Unknown descriptive genre encountered.')

register_check( "Targets reconstructed from descriptive genres",
    np.array_equal(reconstructed_targets.to_numpy(dtype=np.int32), targets), )

register_check( "Metadata targets match numerical target artifact",
    np.array_equal(metadata['class_id'].to_numpy(), targets), )

register_check('Single class per recording', metadata.groupby('recording_id')['class_id'].nunique().eq(1).all())

register_check( "Single class per acoustic group",
    metadata.groupby('acoustic_group_id')['class_id'].nunique().eq(1).all(), )

recording_reference = recordings.set_index('recording_id')

relationship_columns = [ "genre", "class_id", "acoustic_group_id", "redundancy_component_id",
    "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold", "benchmark_eligible",
    *partition_columns, ]

relationship_mismatches = 0

for column in relationship_columns:
    expected_values = metadata['recording_id'].map(recording_reference[column])
    relationship_mismatches += int((~expected_values.eq(metadata[column]).fillna(False)).sum())

register_check( "Recording-to-segment metadata relationships agree", relationship_mismatches == 0,
    relationship_mismatches, )

# Validate experimental partition independence.

register_check('Expected experimental configuration count', len(partition_columns) == 11)

for partition_column in partition_columns:
    register_check( f"{partition_column}: valid partition roles",
        set(metadata[partition_column]) == expected_roles, )
    role_sets = {}
    for role in sorted(expected_roles):
        role_metadata = metadata.loc[metadata[partition_column].eq(role)]
        role_sets[role] = { "recordings": set(role_metadata['recording_id']),
            "groups": set(role_metadata['acoustic_group_id']),
            "features": set(role_metadata['feature_index']), "classes": set(role_metadata['class_id']), }
    for role_a, role_b in combinations(('train', 'validation', 'test'), 2):
        recording_overlap = len(role_sets[role_a]['recordings'] & role_sets[role_b]['recordings'])
        group_overlap = len(role_sets[role_a]['groups'] & role_sets[role_b]['groups'])
        feature_overlap = len(role_sets[role_a]['features'] & role_sets[role_b]['features'])
        classes_preserved = ( role_sets[role_a]['classes'] == expected_classes
            and role_sets[role_b]['classes'] == expected_classes )
        partition_records.append({ "partition": partition_column, "role_a": role_a, "role_b": role_b,
            "recording_overlap": recording_overlap, "acoustic_group_overlap": group_overlap,
            "feature_overlap": feature_overlap, "all_classes_preserved": classes_preserved, "passed": (
                recording_overlap == 0 and group_overlap == 0 and (feature_overlap == 0) and classes_preserved
            ), })

register_check('Expected number of partition role pairs', len(partition_records) == 33)

register_check('All partition role pairs remain independent', all((row['passed'] for row in partition_records)))

# Verify the cyclic fold assignment for Protocol A.

protocol_a_folds = metadata['protocol_a_fold'].to_numpy()

protocol_a_valid = True

for run in range(1, 6):
    validation_fold = run % 5 + 1
    expected_assignment = np.where( protocol_a_folds == run, "test",
        np.where(protocol_a_folds == validation_fold, 'validation', 'train'), )
    protocol_a_valid &= np.array_equal(expected_assignment, metadata[f'protocol_a_run_{run}'].to_numpy())

register_check('Protocol A cyclic fold assignments preserved', protocol_a_valid)

# Verify the fixed independent test set and development
# fold assignments for Protocol B.

protocol_b_folds = metadata['protocol_b_development_fold'].to_numpy()

protocol_b_valid = True

for run in range(1, 6):
    expected_assignment = np.where( protocol_b_folds == 0, "test",
        np.where(protocol_b_folds == run, 'validation', 'train'), )
    protocol_b_valid &= np.array_equal(expected_assignment, metadata[f'protocol_b_run_{run}'].to_numpy())

register_check('Protocol B development fold assignments preserved', protocol_b_valid)

independent_test_indices = set(metadata.loc[metadata['protocol_b_partition'].eq('test'), 'feature_index'])

benchmark_indices = set(metadata.loc[metadata['benchmark_eligible'].eq(True), 'feature_index'])

register_check( "Expected independent test segment count",
    len(independent_test_indices) == manifest['evaluation']['independent_test_segments'], )

register_check( "Independent test membership is fixed", all(
        set(metadata.loc[metadata[column].eq('test'), 'feature_index']) == independent_test_indices
        for column in [*[f'protocol_b_run_{run}' for run in range(1, 6)], 'fallback_partition'] ), )

register_check( "Expected benchmark segment count",
    len(benchmark_indices) == manifest['evaluation']['benchmark_segments'], )

register_check( "Benchmark excludes independent test observations",
    not benchmark_indices & independent_test_indices, )

expected_benchmark_indices = set( metadata.loc[
        metadata['protocol_a_run_1'].eq('train') & metadata['protocol_b_run_1'].eq('train')
        & metadata["fallback_partition"].eq("train"), "feature_index", ] )

register_check( "Benchmark matches initial training intersection",
    benchmark_indices == expected_benchmark_indices, )

# Validate preprocessing and evaluation configuration.

register_check('Expected audio sample rate', preprocessing['sample_rate'] == 22050)

register_check('Expected recording duration', preprocessing['recording_duration'] == 30.0)

register_check('Expected segment duration', preprocessing['segment_duration'] == 3.0)

register_check('Expected Mel frequency dimensions', preprocessing['n_mels'] == features.shape[1])

register_check( "Global Z-score normalization configured",
    preprocessing['feature_normalization'] == 'global_zscore', )

register_check( "Normalization is restricted to training data",
    preprocessing['normalization_fit_scope'] == 'training_only', )

register_check('Normalization epsilon preserved', preprocessing['normalization_epsilon'] == 1e-08)

register_check( "Stored features precede Z-score normalization",
    preprocessing['store_before_zscore'] and (not manifest['normalization']['stored_features_normalized']), )

register_check('Normalization parameters remain unfitted', not manifest['normalization']['parameters_fitted'])

register_check( "Experimental protocol remains unselected",
    evaluation['selected_protocol'] is None and manifest['evaluation']['selected_protocol'] is None, )

register_check( "Integrated dataset validation passed",
    validation_document['integrated_validation_summary']['all_mandatory_checks_passed'], )

register_check( "Serialization round-trip validation passed",
    validation_document['serialization_round_trip_completed']
    and manifest['validation']['serialization_round_trip_passed'], )

# Return the independent validation report as JSON.

passed_checks = sum((check['Passed'] for check in checks))

report = { "process_id": os.getpid(), "python_executable": sys.executable,
    "python_version": sys.version.split()[0], "numpy_version": np.__version__,
    "pandas_version": pd.__version__, "dataset_version": manifest["dataset_version"],
    "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
    "target_shape": list(targets.shape), "target_dtype": str(targets.dtype),
    "recordings": int(metadata['recording_id'].nunique()),
    "acoustic_groups": int(metadata['acoustic_group_id'].nunique()), "segments": len(metadata),
    "inspected_feature_values": int(inspected_feature_values), "nonfinite_feature_values": nonfinite_values,
    "required_artifacts_verified": len(fingerprint_records),
    "partition_role_pairs_audited": len(partition_records), "recording_relationship_mismatches": (
        relationship_mismatches ), "passed_checks": passed_checks, "total_checks": len(checks),
    "all_checks_passed": passed_checks == len(checks), "checks": checks,
    "artifact_fingerprints": fingerprint_records, "partition_audit": partition_records,
    "normalization_parameters_fitted": False, "predictive_models_trained": False, "execution_seconds": (
        perf_counter() - validation_start ), }

print(json.dumps(report, allow_nan=False))

sys.exit(0 if report['all_checks_passed'] else 1)
