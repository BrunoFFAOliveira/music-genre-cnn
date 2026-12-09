"""Strict audio loading and configurable waveform standardization."""
import numpy as np
import librosa
import soundfile as sf

def load_original_audio(audio_path):
    """
    Load an original audio recording without modifying its
    sampling rate, channel configuration or amplitude.

    Parameters
    ----------
    audio_path : Path
        Path to the original audio recording.

    Returns
    -------
    waveform : np.ndarray
        Original audio samples with shape
        (number_of_samples, number_of_channels).

    sample_rate : int
        Original sampling rate.
    """

    # SoundFile successfully decoded every retained recording
    # during the audio integrity verification stage.
    waveform, sample_rate = sf.read(str(audio_path), dtype='float32', always_2d=True)

    # Validate the original decoded waveform.
    if waveform.ndim != 2:
        raise ValueError(f'Unexpected waveform dimensions: {waveform.shape}')
    if waveform.size == 0:
        raise ValueError("The decoded waveform is empty.")
    if sample_rate <= 0:
        raise ValueError("Invalid original sampling rate.")
    if not np.isfinite(waveform).all():
        raise ValueError('The original waveform contains non-finite values.')
    return waveform, int(sample_rate)

def standardize_audio(waveform, original_sample_rate, config):
    """
    Standardize an audio recording according to the selected
    baseline preprocessing configuration.

    Processing steps
    ----------------
    1. Convert multichannel audio to mono when necessary.
    2. Resample audio when its sampling rate differs from the target.
    3. Standardize the recording duration through truncation
       or zero-padding.
    4. Preserve waveform amplitude without normalization.
    5. Validate the standardized waveform.

    Returns
    -------
    standardized_waveform : np.ndarray
        Standardized mono waveform with a fixed number of samples.

    processing_metadata : dict
        Information describing the transformations applied.
    """
    target_sample_rate = config["sample_rate"]
    target_recording_samples = round(target_sample_rate * config["recording_duration"])
    audio_dtype = np.dtype(config["dtype"])

    # Step 1: Record original audio properties
    original_n_samples = waveform.shape[0]
    original_channels = waveform.shape[1]
    original_duration = ( original_n_samples / original_sample_rate )

    # Step 2: Channel standardization

    # Convert multichannel recordings to mono by averaging
    # their channels.
    #
    # Existing mono recordings are preserved without applying
    # an unnecessary transformation.
    mono_conversion_applied = original_channels != 1
    if mono_conversion_applied:
        waveform = np.mean(waveform, axis=1, dtype=np.float32)
    else:
        waveform = waveform[:, 0]

    # Step 3: Sampling rate standardization

    # Resampling is only performed when the original sampling
    # rate differs from the selected target sampling rate.
    resampling_applied = ( original_sample_rate != target_sample_rate )
    if resampling_applied:
        waveform = librosa.resample( waveform, orig_sr=original_sample_rate, target_sr=target_sample_rate,
            res_type=config["resample_type"] )
    waveform = np.asarray(waveform, dtype=audio_dtype)
    samples_before_duration_standardization = len(waveform)
    duration_before_standardization = ( samples_before_duration_standardization / target_sample_rate )

    # Step 4: Recording duration standardization

    # Longer recordings are truncated at the end.
    #
    # Shorter recordings are padded with zeros at the end.
    #
    # Recordings already containing the target number of samples
    # are preserved without duration modification.
    trimmed_samples = 0
    padded_samples = 0
    if len(waveform) > target_recording_samples:
        trimmed_samples = ( len(waveform) - target_recording_samples )
        standardized_waveform = ( waveform[:target_recording_samples] )
        duration_adjustment = "truncated"
    elif len(waveform) < target_recording_samples:
        padded_samples = ( target_recording_samples - len(waveform) )
        standardized_waveform = np.pad( waveform, pad_width=(0, padded_samples), mode="constant",
            constant_values=0 )
        duration_adjustment = "zero_padded"
    else:
        standardized_waveform = waveform
        duration_adjustment = "unchanged"

    # Step 5: Numerical precision and amplitude preservation

    # No peak normalization, RMS normalization or waveform
    # Z-score normalization is applied.
    #
    # The original relative amplitude information is preserved.
    # Feature normalization will subsequently be fitted using
    # training data only.
    standardized_waveform = np.ascontiguousarray(standardized_waveform, dtype=audio_dtype)

    # Step 6: Validate the standardized waveform
    if standardized_waveform.ndim != 1:
        raise ValueError('The standardized waveform is not one-dimensional.')
    if len(standardized_waveform) != target_recording_samples:
        raise ValueError('Incorrect standardized recording length.')
    if not np.isfinite(standardized_waveform).all():
        raise ValueError('The standardized waveform contains non-finite values.')
    if not np.any(standardized_waveform != 0):
        raise ValueError('The standardized waveform is entirely silent.')
    if standardized_waveform.dtype != audio_dtype:
        raise ValueError('Incorrect standardized waveform numerical precision.')

    # Step 7: Collect transformation metadata
    processing_metadata = { "original_sample_rate": original_sample_rate,
        "original_channels": original_channels, "original_n_samples": original_n_samples,
        "original_duration_seconds": original_duration, "mono_conversion_applied": mono_conversion_applied,
        "resampling_applied": resampling_applied, "samples_before_duration_standardization": (
            samples_before_duration_standardization ), "duration_before_standardization_seconds": (
            duration_before_standardization ), "duration_adjustment": duration_adjustment,
        "trimmed_samples": trimmed_samples, "padded_samples": padded_samples, "trimmed_seconds": (
            trimmed_samples / target_sample_rate ), "padded_seconds": ( padded_samples / target_sample_rate ),
        "trimmed_percentage": ( 100 * trimmed_samples / samples_before_duration_standardization ),
        "padding_percentage": ( 100 * padded_samples / target_recording_samples ),
        "processed_sample_rate": target_sample_rate, "processed_channels": 1,
        "processed_n_samples": len(standardized_waveform), "processed_duration_seconds": (
            len(standardized_waveform) / target_sample_rate ), "waveform_normalization_applied": False,
        "processed_amplitude_min": float(np.min(standardized_waveform)),
        "processed_amplitude_max": float(np.max(standardized_waveform)),
        "processed_peak_amplitude": float(np.max(np.abs(standardized_waveform))),
        "processed_mean_absolute_amplitude": float(np.mean(np.abs(standardized_waveform))),
        "processed_signal_std": float(np.std(standardized_waveform)),
        "processed_finite_samples": bool(np.isfinite(standardized_waveform).all()),
        "processed_is_silent": bool(not np.any(standardized_waveform != 0)),
        "processed_dtype": str(standardized_waveform.dtype) }
    return standardized_waveform, processing_metadata
