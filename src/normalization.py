"""Training-only population statistics and feature normalization."""
import hashlib
from time import perf_counter
import numpy as np

def validate_normalization_indices(feature_array, feature_indices):
    """
    Validate explicitly supplied feature indices.

    Parameters
    ----------
    feature_array : numpy.ndarray
        Original feature collection.

    feature_indices : array-like
        Indices identifying the selected observations.

    Returns
    -------
    numpy.ndarray
        Validated one-dimensional integer feature indices.
    """
    indices = np.asarray(feature_indices)
    if indices.ndim != 1:
        raise ValueError('Feature indices must be one-dimensional.')
    if indices.size == 0:
        raise ValueError('At least one feature index is required.')
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError('Feature indices must contain integer values.')
    indices = indices.astype(np.int64, copy=False)
    if np.any(indices < 0):
        raise IndexError('Negative feature indices are not permitted.')
    if np.any(indices >= feature_array.shape[0]):
        raise IndexError('Feature indices exceed the available observations.')
    if np.unique(indices).size != indices.size:
        raise ValueError('Duplicate feature indices are not permitted.')
    return indices

def combine_population_statistics( current_count, current_mean, current_m2, batch_count, batch_mean, batch_m2
):
    """
    Combine two populations using their counts, means and
    sums of squared deviations.

    M2 represents the sum of squared deviations from the mean.

    The combined statistics are calculated using a numerically
    stable parallel variance formulation.
    """
    if batch_count == 0:
        return current_count, current_mean, current_m2
    if current_count == 0:
        return batch_count, batch_mean, batch_m2
    combined_count = current_count + batch_count
    mean_difference = batch_mean - current_mean
    combined_mean = ( current_mean + mean_difference * batch_count / combined_count )
    combined_m2 = (
        current_m2 + batch_m2 + mean_difference ** 2 * current_count * batch_count / combined_count )
    return combined_count, combined_mean, combined_m2

def fit_global_zscore( feature_array, training_indices, batch_size=64, epsilon=1e-8, minimum_std=1e-8 ):
    """
    Estimate global Z-score parameters using only explicitly
    supplied training feature indices.

    The function processes feature batches using float64
    statistical precision.

    No original feature values are modified.
    """
    if ( not isinstance(batch_size, (int, np.integer)) or batch_size <= 0 ):
        raise ValueError('Batch size must be a positive integer.')
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Epsilon must be finite and positive.')
    if not np.isfinite(minimum_std) or minimum_std <= 0:
        raise ValueError('Minimum standard deviation must be finite and positive.')
    training_indices = validate_normalization_indices(feature_array, training_indices)
    total_count = 0
    global_mean = 0.0
    global_m2 = 0.0
    fit_start = perf_counter()

    # Process only the explicitly supplied training observations.
    for start in range(0, len(training_indices), batch_size):
        batch_indices = training_indices[start:start + batch_size]
        batch = np.asarray(feature_array[batch_indices], dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError('Non-finite training feature values detected.')
        batch_count = batch.size
        batch_mean = float(np.mean(batch, dtype=np.float64))
        batch_m2 = float(np.sum(np.square(batch - batch_mean), dtype=np.float64))
        total_count, global_mean, global_m2 = ( combine_population_statistics( total_count, global_mean,
                global_m2, batch_count, batch_mean, batch_m2 ) )
    if total_count == 0:
        raise ValueError('No feature values were processed.')
    global_variance = max(global_m2 / total_count, 0.0)
    global_std = float(np.sqrt(global_variance))
    if not np.isfinite(global_mean):
        raise ValueError('The estimated global mean is not finite.')
    if not np.isfinite(global_std):
        raise ValueError('The estimated global standard deviation is not finite.')
    if global_std < minimum_std:
        raise ValueError('Training feature variance is too small for normalization.')
    return { "method": "global_zscore", "mean": float(global_mean), "variance": float(global_variance),
        "std": global_std, "epsilon": float(epsilon), "denominator": float(global_std + epsilon),
        "n_features": int(len(training_indices)), "n_values": int(total_count), "ddof": 0,
        "statistics_dtype": "float64", "output_dtype": "float32",
        "fit_seconds": float(perf_counter() - fit_start) }

def apply_global_zscore(feature_batch, normalization_parameters):
    """
    Apply previously estimated global Z-score parameters.

    This function does not estimate new normalization parameters.

    The original input remains unchanged and the normalized
    output is returned using float32 precision.
    """
    mean = float(normalization_parameters["mean"])
    std = float(normalization_parameters["std"])
    epsilon = float(normalization_parameters["epsilon"])
    if not np.isfinite(mean):
        raise ValueError('Invalid normalization mean.')
    if not np.isfinite(std) or std <= 0:
        raise ValueError('Invalid normalization standard deviation.')
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Invalid normalization epsilon.')
    feature_batch = np.asarray(feature_batch)
    if not np.isfinite(feature_batch).all():
        raise ValueError('Non-finite input feature values detected.')

    # Perform the transformation without modifying the input.
    normalized_batch = ((feature_batch.astype(np.float64, copy=False) - mean) / (std + epsilon)).astype(np.float32)
    if not np.isfinite(normalized_batch).all():
        raise ValueError('Non-finite normalized feature values detected.')
    return normalized_batch

def get_experimental_feature_indices( metadata_df, partition_column, partition_name ):
    """
    Retrieve feature indices for an explicitly identified
    experimental partition.
    """
    if partition_column not in metadata_df.columns:
        raise KeyError(f'Unknown partition column: {partition_column}')
    if partition_name not in {'train', 'validation', 'test'}:
        raise ValueError(f'Invalid partition name: {partition_name}')
    indices = metadata_df.loc[metadata_df[partition_column].eq(partition_name), 'feature_index'].to_numpy(dtype=np.int64)
    if indices.size == 0:
        raise ValueError(f'No observations found for {partition_column}: {partition_name}')
    return indices

def fit_experimental_normalization( feature_array, metadata_df, partition_column, batch_size=64, epsilon=1e-8
):
    """
    Estimate normalization parameters exclusively from the
    training observations of a specified experimental run.

    This function is defined for subsequent model development.
    It is not executed during the current preprocessing stage.
    """
    allowed_partition_columns = (
        [f'protocol_a_run_{i}' for i in range(1, 6)] + [f'protocol_b_run_{i}' for i in range(1, 6)]
        + ["fallback_partition"] )
    if partition_column not in allowed_partition_columns:
        raise ValueError('Unknown experimental partition configuration.')

    # Confirm that acoustic groups do not cross partitions.
    group_partition_counts = ( metadata_df.groupby('acoustic_group_id')[partition_column].nunique() )
    if not group_partition_counts.le(1).all():
        raise ValueError('Acoustic groups cross experimental partitions.')

    # Retrieve only training observations.
    training_indices = get_experimental_feature_indices(metadata_df, partition_column, 'train')

    # Fit normalization using training observations only.
    parameters = fit_global_zscore(feature_array, training_indices, batch_size=batch_size, epsilon=epsilon)
    training_metadata = metadata_df.loc[metadata_df[partition_column].eq('train')]
    parameters.update({ "partition_column": partition_column, "fit_partition": "train",
        "n_recordings": int(training_metadata['recording_id'].nunique()),
        "n_acoustic_groups": int(training_metadata['acoustic_group_id'].nunique()),
        "training_indices_sha256": hashlib.sha256(np.sort(training_indices).astype('<i8').tobytes()).hexdigest()
    })
    return parameters
