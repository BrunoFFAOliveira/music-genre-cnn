"""Original audio decoding, preserving sample rate and channels."""
import numpy as np
import librosa
import soundfile as sf

def decode_original_audio(file_path):
    """
    Decode an audio recording while preserving its original
    sampling rate and channel configuration.

    SoundFile is used as the primary decoding backend.
    Librosa is used as an alternative decoding attempt.

    Parameters
    ----------
    file_path : pathlib.Path
        Path to the original audio recording.

    Returns
    -------
    waveform : np.ndarray
        Float32 waveform with shape:
        (number_of_samples, number_of_channels).

    sample_rate : int
        Original audio sampling rate.

    decoder : str
        Audio decoding method used.
    """
    try:
        # SoundFile returns samples along the first axis
        # and audio channels along the second axis.
        waveform, sample_rate = sf.read(str(file_path), dtype='float32', always_2d=True)
        return waveform, int(sample_rate), "soundfile"
    except Exception as soundfile_error:
        try:
            # Preserve the original sampling rate and channels.
            waveform, sample_rate = librosa.load(str(file_path), sr=None, mono=False, dtype=np.float32)

            # Convert Librosa's output to the same dimensional
            # convention used by SoundFile.
            if waveform.ndim == 1:
                waveform = waveform[:, np.newaxis]
            elif waveform.ndim == 2:
                waveform = waveform.T
            else:
                raise ValueError('Unexpected decoded waveform dimensions.')
            return waveform, int(sample_rate), "librosa"
        except Exception as librosa_error:
            raise RuntimeError( f"SoundFile: {type(soundfile_error).__name__}: " f"{soundfile_error}; "
                f"Librosa: {type(librosa_error).__name__}: " f"{librosa_error}" ) from librosa_error
