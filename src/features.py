"""Log-Mel extraction shared by preprocessing and inference."""
import numpy as np
import librosa

def extract_log_mel_spectrogram( waveform, config, mel_basis ):
    """
    Convert a standardized audio segment into a fixed-dimensional
    Log-Mel spectrogram suitable for CNN input.

    Parameters
    ----------
    waveform : numpy.ndarray
        One-dimensional standardized audio segment.

    config : dict
        Predefined audio and feature extraction configuration.

    mel_basis : numpy.ndarray
        Precomputed Mel filter bank.

    Returns
    -------
    numpy.ndarray
        Log-Mel spectrogram with shape
        (n_mels, n_frames, 1) and float32 precision.
    """

    # Validate the waveform representation
    waveform = np.asarray(waveform, dtype=np.float32)
    expected_segment_samples = int(round(config['sample_rate'] * config['segment_duration']))
    if waveform.ndim != 1:
        raise ValueError('The input waveform must be one-dimensional.')
    if waveform.size != expected_segment_samples:
        raise ValueError(f'Expected {expected_segment_samples} samples, received {waveform.size}.')
    if not np.isfinite(waveform).all():
        raise ValueError('The input waveform contains non-finite values.')
    expected_mel_basis_shape = ( config["n_mels"], config["n_fft"] // 2 + 1 )
    if mel_basis.shape != expected_mel_basis_shape:
        raise ValueError('Unexpected Mel filter bank dimensions.')

    # Calculate the complex Short-Time Fourier Transform
    stft_matrix = librosa.stft( y=waveform, n_fft=config["n_fft"], hop_length=config["hop_length"],
        win_length=config["win_length"], window=config["window"], center=config["center"],
        pad_mode=config["pad_mode"], dtype=np.complex64 )

    # Calculate the linear-frequency power spectrogram
    power_spectrogram = np.abs(stft_matrix)

    # Perform the power transformation in place to avoid
    # allocating an unnecessary second magnitude array.
    np.power(power_spectrogram, config['power'], out=power_spectrogram)

    # Project the power spectrogram onto the Mel scale
    mel_power_spectrogram = ( mel_basis @ power_spectrogram )

    # Apply logarithmic compression
    log_mel_spectrogram = librosa.power_to_db( mel_power_spectrogram, ref=config["db_reference"],
        amin=config["amin"], top_db=config["top_db"] )

    # Ensure the required numerical representation
    log_mel_spectrogram = np.asarray(log_mel_spectrogram, dtype=np.float32)

    # Introduce the CNN channel dimension
    log_mel_spectrogram = ( log_mel_spectrogram[..., np.newaxis] )

    # Validate the resulting feature representation
    stft_padding = ( config['n_fft'] // 2 if config['center'] else 0 )
    expected_frames = 1 + ( expected_segment_samples + 2 * stft_padding - config['n_fft']
    ) // config["hop_length"]
    expected_output_shape = ( config["n_mels"], expected_frames, 1 )
    if log_mel_spectrogram.shape != expected_output_shape:
        raise RuntimeError(f'Unexpected Log-Mel spectrogram dimensions: {log_mel_spectrogram.shape}')
    if not np.isfinite(log_mel_spectrogram).all():
        raise RuntimeError('The extracted spectrogram contains non-finite values.')
    return log_mel_spectrogram
