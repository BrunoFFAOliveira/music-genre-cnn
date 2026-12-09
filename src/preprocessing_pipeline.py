"""Standalone preprocessing implementation extracted from the validated development notebook.

This module retains the original processing stages and scientific validation checks.
Run it via prepare_data.py, which handles backup, rollback and reproducibility checks.
No notebook, TensorFlow, or interactive display is required.
"""
from pathlib import Path
import os
import sys


def display(*objects):
    """Write notebook-style diagnostics to the terminal/log without IPython."""
    for value in objects:
        if isinstance(value, pd.DataFrame):
            print(value.to_string(max_rows=40, max_cols=16))
        elif isinstance(value, pd.Series):
            print(value.to_string(max_rows=40))
        else:
            print(value)


def save_current_figure():
    """Save diagnostic figures without a graphical interface."""
    global figure_number
    figure_number += 1
    figure = plt.gcf()
    figure.savefig(report_dir / f"diagnostic_{figure_number:02d}.png", dpi=120, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != project:
        raise RuntimeError("Run this worker from the project root through prepare_data.py.")
    output = project / "Data" / "processed"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise RuntimeError("Refusing to overwrite an existing dataset. Use prepare_data.py.")
    report_dir = Path(os.environ["MUSIC_PREPARATION_REPORT_DIR"]).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_number = 0

    # ---- Source notebook code cell 3 ----
    print("\n[Preprocessing stage 3]", flush=True)
    # 2.2. ENVIRONMENT AND CONFIGURATION

    # 1. IMPORT REQUIRED LIBRARIES

    # Standard Python libraries
    import sys
    import os
    import json
    import random
    import hashlib
    import platform

    from pathlib import Path
    from collections import Counter
    from itertools import combinations
    from time import perf_counter

    # Numerical computation and data manipulation
    import numpy as np
    import pandas as pd

    # Audio loading and signal processing
    import librosa
    import librosa.display
    import soundfile as sf

    # Visualization
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Dataset partitioning and label encoding
    import sklearn

    from sklearn.model_selection import ( train_test_split, StratifiedKFold, StratifiedGroupKFold )

    from sklearn.preprocessing import LabelEncoder

    # Progress monitoring and notebook display
    import tqdm

    from tqdm import tqdm as progress_bar

    # 2. COMPUTATIONAL ENVIRONMENT

    # Record software versions for reproducibility.
    software_versions = { "Python": platform.python_version(), "NumPy": np.__version__, "Pandas": pd.__version__,
        "Librosa": librosa.__version__, "SoundFile": sf.__version__, "Matplotlib": matplotlib.__version__,
        "Seaborn": sns.__version__, "Scikit-learn": sklearn.__version__, "Tqdm": tqdm.__version__ }

    print("COMPUTATIONAL ENVIRONMENT")

    print(f"Operating system: {platform.system()}")
    print(f"Python executable: {sys.executable}")
    print(f"Processor: {platform.processor()}")
    print(f"Logical CPU cores: {os.cpu_count()}")

    print("\nSOFTWARE VERSIONS")

    display(pd.DataFrame(software_versions.items(), columns=['Library', 'Version']))

    # 3. PROJECT DIRECTORY CONFIGURATION

    # The notebook is expected to run from the project root.
    # Relative paths improve portability across different systems.

    PROJECT_DIR = Path.cwd().resolve()

    DATA_DIR = PROJECT_DIR / "Data"
    AUDIO_DIR = DATA_DIR / "genres_original"

    # Store generated features inside the existing Data directory.
    # This prevents large processed datasets from being committed
    # to the Git repository when Data/ is ignored.
    PROCESSED_DIR = DATA_DIR / "processed"

    # Define the future output file paths.
    FEATURES_PATH = PROCESSED_DIR / "log_mel_features.npy"
    SEGMENT_METADATA_PATH = PROCESSED_DIR / "segment_metadata.csv"
    RECORDING_METADATA_PATH = PROCESSED_DIR / "recording_metadata.csv"
    CONFIG_PATH = PROCESSED_DIR / "preprocessing_config.json"
    CLASS_MAPPING_PATH = PROCESSED_DIR / "class_mapping.json"

    # Verify that the required input directories exist.
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {DATA_DIR}')

    if not AUDIO_DIR.is_dir():
        raise FileNotFoundError(f'Original audio directory not found: {AUDIO_DIR}')

    # Create the output directory if it does not already exist.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("PROJECT DIRECTORY CONFIGURATION")

    print(f"Project directory:   {PROJECT_DIR}")
    print(f"Dataset directory:   {DATA_DIR}")
    print(f"Audio directory:     {AUDIO_DIR}")
    print(f"Processed directory: {PROCESSED_DIR}")

    print("\nRequired input directories are accessible.")
    print("Output directory is available.")

    # 4. CENTRALIZED PREPROCESSING CONFIGURATION

    # All acoustic preprocessing parameters are defined here.
    # The same configuration must be reused during inference.

    PREPROCESSING_CONFIG = {

        # Reproducibility
        "random_seed": 42,

        # Audio signal configuration
        "sample_rate": 22050, "mono": True, "recording_duration": 30.0,
        "recording_duration_handling": "trim_or_zero_pad", "waveform_normalization": None,

        # Resampling configuration for non-standard audio inputs
        "resample_type": "soxr_hq",

        # Audio segmentation
        "segment_duration": 3.0, "segment_overlap": 0.0,

        # Short-Time Fourier Transform configuration
        "n_fft": 2048, "win_length": 2048, "hop_length": 512, "window": "hann", "center": True,
        "pad_mode": "constant",

        # Mel filter bank configuration
        "n_mels": 128, "fmin": 0.0, "fmax": 11025.0, "htk": False, "mel_norm": "slaney", "power": 2.0,

        # Logarithmic compression
        "db_reference": 1.0, "amin": 1e-10, "top_db": 80.0,

        # Training-specific feature normalization
        "feature_normalization": "global_zscore", "normalization_epsilon": 1e-8,
        "normalization_fit_scope": "training_only",

        # Feature storage configuration
        "store_before_zscore": True, "spectrogram_resize": None, "dtype": "float32", "input_channels": 1,

        # Baseline augmentation strategy
        "data_augmentation": False,

        # Expected dataset properties established during EDA
        "expected_num_classes": 10 }

    # 5. CANDIDATE EXPERIMENTAL EVALUATION PROTOCOLS

    # The final protocol will be selected after benchmarking
    # the computational requirements of CNN training.
    #
    # All protocols must preserve recording-group independence.

    EVALUATION_CONFIG = { "selected_protocol": None,

        # Protocol A:
        # Five fixed folds with rotational train/validation/test
        # assignments.
        "protocol_a": { "name": "stratified_grouped_5fold", "n_splits": 5, "training_folds": 3,
            "validation_folds": 1, "test_folds": 1, "train_fraction": 0.60, "validation_fraction": 0.20,
            "test_fraction": 0.20 },

        # Protocol B:
        # Independent holdout test set combined with five-fold
        # cross-validation on the development dataset.
        "protocol_b": { "name": "stratified_grouped_5fold_independent_test", "development_fraction": 0.85,
            "independent_test_fraction": 0.15, "n_splits": 5, "training_folds": 4, "validation_folds": 1,
            "train_fraction_per_run": 0.68, "validation_fraction_per_run": 0.17, "test_fraction": 0.15 },

        # Computationally less expensive fallback protocol.
        "fallback_protocol": { "name": "stratified_grouped_holdout", "train_fraction": 0.70,
            "validation_fraction": 0.15, "test_fraction": 0.15 } }

    # 6. RANDOM SEED INITIALIZATION

    # Initialize Python and NumPy random number generators.
    # TensorFlow seeds will be configured during model development.

    RANDOM_SEED = PREPROCESSING_CONFIG["random_seed"]

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # 7. DERIVED PREPROCESSING PARAMETERS

    # Calculate derived parameters from the centralized
    # configuration instead of defining them independently.

    SAMPLE_RATE = PREPROCESSING_CONFIG["sample_rate"]

    RECORDING_SAMPLES = int(round(SAMPLE_RATE * PREPROCESSING_CONFIG['recording_duration']))

    SEGMENT_SAMPLES = int(round(SAMPLE_RATE * PREPROCESSING_CONFIG['segment_duration']))

    # Number of waveform samples between consecutive segments.
    SEGMENT_STEP = int(round(SEGMENT_SAMPLES * (1 - PREPROCESSING_CONFIG['segment_overlap'])))

    # Number of complete segments per standardized recording.
    SEGMENTS_PER_RECORDING = ( 1 + (RECORDING_SAMPLES - SEGMENT_SAMPLES) // SEGMENT_STEP )

    # Calculate the number of STFT frequency bins.
    N_FREQUENCY_BINS = ( PREPROCESSING_CONFIG["n_fft"] // 2 + 1 )

    # Calculate the effective waveform length after STFT padding.
    STFT_PADDING = ( PREPROCESSING_CONFIG['n_fft'] // 2 if PREPROCESSING_CONFIG['center'] else 0 )

    PADDED_SEGMENT_SAMPLES = ( SEGMENT_SAMPLES + 2 * STFT_PADDING )

    # Calculate the expected number of temporal STFT frames.
    N_FRAMES = (
        1 + (PADDED_SEGMENT_SAMPLES - PREPROCESSING_CONFIG['n_fft']) // PREPROCESSING_CONFIG['hop_length'] )

    # Expected two-dimensional feature representation.
    SPECTROGRAM_SHAPE = ( PREPROCESSING_CONFIG["n_mels"], N_FRAMES )

    # Expected CNN input shape using channels-last format.
    INPUT_SHAPE = ( PREPROCESSING_CONFIG["n_mels"], N_FRAMES, PREPROCESSING_CONFIG["input_channels"] )

    # Calculate additional signal processing properties.
    NYQUIST_FREQUENCY = SAMPLE_RATE / 2

    WINDOW_DURATION_MS = ( PREPROCESSING_CONFIG['win_length'] / SAMPLE_RATE * 1000 )

    HOP_DURATION_MS = ( PREPROCESSING_CONFIG['hop_length'] / SAMPLE_RATE * 1000 )

    FREQUENCY_BIN_SPACING = ( SAMPLE_RATE / PREPROCESSING_CONFIG['n_fft'] )

    STFT_OVERLAP = ( 1 - PREPROCESSING_CONFIG['hop_length'] / PREPROCESSING_CONFIG['win_length'] )

    # Preserve the derived parameters for future serialization.
    DERIVED_CONFIG = { "recording_samples": RECORDING_SAMPLES, "segment_samples": SEGMENT_SAMPLES,
        "segment_step_samples": SEGMENT_STEP, "segments_per_recording": SEGMENTS_PER_RECORDING,
        "n_frequency_bins": N_FREQUENCY_BINS, "n_frames": N_FRAMES, "spectrogram_shape": list(SPECTROGRAM_SHAPE),
        "input_shape": list(INPUT_SHAPE), "nyquist_frequency": NYQUIST_FREQUENCY,
        "window_duration_ms": WINDOW_DURATION_MS, "hop_duration_ms": HOP_DURATION_MS,
        "frequency_bin_spacing": FREQUENCY_BIN_SPACING, "stft_overlap": STFT_OVERLAP }

    # 8. CONFIGURATION VALIDATION AND SUMMARY

    # Verify the internal consistency of the selected
    # preprocessing configuration.

    configuration_checks = { "Positive sampling rate": SAMPLE_RATE > 0, "Positive recording duration":
            RECORDING_SAMPLES > 0, "Valid segment duration": 0 < SEGMENT_SAMPLES <= RECORDING_SAMPLES,
        "Valid segment overlap": 0 <= PREPROCESSING_CONFIG["segment_overlap"] < 1, "Positive segment step":
            SEGMENT_STEP > 0, "Valid FFT and window lengths":
            0 < PREPROCESSING_CONFIG['win_length'] <= PREPROCESSING_CONFIG['n_fft'], "Valid hop length":
            0 < PREPROCESSING_CONFIG['hop_length'] <= PREPROCESSING_CONFIG['win_length'], "Valid frequency range":
            0 <= PREPROCESSING_CONFIG['fmin'] < PREPROCESSING_CONFIG['fmax'] <= NYQUIST_FREQUENCY,
        "Valid number of Mel bands": 0 < PREPROCESSING_CONFIG['n_mels'] <= N_FREQUENCY_BINS,
        "Positive spectrogram power": PREPROCESSING_CONFIG["power"] > 0, "Positive decibel reference":
            PREPROCESSING_CONFIG["db_reference"] > 0, "Positive logarithmic power floor":
            PREPROCESSING_CONFIG["amin"] > 0, "Positive dynamic range limit": PREPROCESSING_CONFIG["top_db"] > 0,
        "Positive normalization epsilon": PREPROCESSING_CONFIG["normalization_epsilon"] > 0,
        "Valid spectrogram frame count": N_FRAMES > 0, "Training-specific normalization":
            PREPROCESSING_CONFIG['normalization_fit_scope'] == 'training_only',
        "Normalization-independent feature storage": PREPROCESSING_CONFIG["store_before_zscore"] is True,
        "Valid numerical precision": PREPROCESSING_CONFIG["dtype"] == "float32",
        "Valid Protocol A fold allocation": ( EVALUATION_CONFIG["protocol_a"]["training_folds"] +
                EVALUATION_CONFIG["protocol_a"]["validation_folds"] +
                EVALUATION_CONFIG["protocol_a"]["test_folds"] ) == EVALUATION_CONFIG["protocol_a"]["n_splits"],
        "Valid Protocol B development and test proportions": np.isclose(
                EVALUATION_CONFIG["protocol_b"]["development_fraction"] +
                EVALUATION_CONFIG["protocol_b"]["independent_test_fraction"], 1.0 ),
        "Valid Protocol B fold allocation": ( EVALUATION_CONFIG["protocol_b"]["training_folds"] +
                EVALUATION_CONFIG["protocol_b"]["validation_folds"]
            ) == EVALUATION_CONFIG["protocol_b"]["n_splits"], "Valid fallback partition proportions": np.isclose(
                EVALUATION_CONFIG["fallback_protocol"]["train_fraction"] +
                EVALUATION_CONFIG["fallback_protocol"]["validation_fraction"] +
                EVALUATION_CONFIG["fallback_protocol"]["test_fraction"], 1.0 ) }

    # Identify any failed configuration checks.
    failed_checks = [check_name for check_name, result in configuration_checks.items() if not result]

    # Stop execution if the configuration is inconsistent.
    if failed_checks:
        raise ValueError(f'Invalid preprocessing configuration: {failed_checks}')

    # 8.1. DISPLAY BASELINE PREPROCESSING CONFIGURATION

    print("\n" + "=" * 65)
    print("BASELINE PREPROCESSING CONFIGURATION")

    # Convert values to strings exclusively for presentation.
    # This preserves scientific notation for small numerical
    # constants and prevents misleading rounding to zero.
    #
    # The original configuration dictionary retains its
    # numerical values and data types.

    configuration_display_df = pd.DataFrame(
        [{'Parameter': parameter, 'Value': str(value)} for parameter, value in PREPROCESSING_CONFIG.items()] )

    display(configuration_display_df)

    # 8.2. DISPLAY DERIVED SIGNAL PROCESSING PARAMETERS

    print("\n" + "=" * 65)
    print("DERIVED SIGNAL PROCESSING PARAMETERS")

    print(f"Recording samples:       {RECORDING_SAMPLES:,}")
    print(f"Segment samples:         {SEGMENT_SAMPLES:,}")
    print(f"Segment step:            {SEGMENT_STEP:,}")
    print(f"Segments per recording:  {SEGMENTS_PER_RECORDING}")
    print(f"Nyquist frequency:       {NYQUIST_FREQUENCY:,.2f} Hz")
    print(f"STFT frequency bins:     {N_FREQUENCY_BINS}")
    print(f"Window duration:         {WINDOW_DURATION_MS:.2f} ms")
    print(f"Hop duration:            {HOP_DURATION_MS:.2f} ms")
    print(f"Frequency-bin spacing:   {FREQUENCY_BIN_SPACING:.2f} Hz")
    print(f"STFT window overlap:     {STFT_OVERLAP * 100:.2f}%")
    print(f"Temporal frames:         {N_FRAMES}")
    print(f"Spectrogram shape:       {SPECTROGRAM_SHAPE}")
    print(f"Expected CNN input:      {INPUT_SHAPE}")
    print(f"Numerical precision:     {PREPROCESSING_CONFIG['dtype']}")

    # Explicitly display numerical stabilization constants.
    print(f"Minimum power floor:     {PREPROCESSING_CONFIG['amin']:.1e}")

    print(f"Normalization epsilon:   {PREPROCESSING_CONFIG['normalization_epsilon']:.1e}")

    # 8.3. DISPLAY CANDIDATE EVALUATION PROTOCOLS

    print("\n" + "=" * 65)
    print("CANDIDATE EVALUATION PROTOCOLS")

    # Present all candidate protocols in a compact table.

    evaluation_protocol_summary_df = pd.DataFrame([ { "Protocol": "A", "Method": "Stratified Grouped 5-Fold CV",
            "Training (%)": 60, "Validation (%)": 20, "Testing (%)": 20, "CV runs": 5 }, { "Protocol": "B",
            "Method": "Grouped 5-Fold CV + Independent Test", "Training (%)": 68, "Validation (%)": 17,
            "Testing (%)": 15, "CV runs": 5 }, { "Protocol": "Fallback", "Method": "Stratified Grouped Holdout",
            "Training (%)": 70, "Validation (%)": 15, "Testing (%)": 15, "CV runs": 0 } ])

    display(evaluation_protocol_summary_df)

    print('\nProtocol B may require an additional final training run after cross-validation.')

    print('Final protocol selection: Pending training benchmark')

    # 8.4. DISPLAY CONFIGURATION VALIDATION RESULTS

    print("\n" + "=" * 65)
    print("CONFIGURATION VALIDATION")

    display(pd.DataFrame(configuration_checks.items(), columns=['Validation check', 'Passed']))

    print(f'\nPassed checks: {sum(configuration_checks.values())}/{len(configuration_checks)}')

    print("\nEnvironment and configuration initialized successfully.")

    # ---- Source notebook code cell 5 ----
    print("\n[Preprocessing stage 5]", flush=True)
    from src.audio_io import decode_original_audio

    # 2.3. AUDIO INVENTORY AND INTEGRITY VERIFICATION

    # 1. DISCOVER ORIGINAL AUDIO RECORDINGS

    # Discover WAV files recursively and sort their paths to
    # establish a deterministic recording order.

    audio_paths = sorted( path for path in AUDIO_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav" )

    if not audio_paths:
        raise FileNotFoundError(f'No WAV files were found in: {AUDIO_DIR}')

    # Identify the musical genres from the directory structure.
    discovered_genres = sorted({path.relative_to(AUDIO_DIR).parts[0] for path in audio_paths})

    print("ORIGINAL AUDIO INVENTORY")

    print(f"Discovered WAV files: {len(audio_paths):,}")
    print(f"Discovered genres:    {len(discovered_genres)}")
    print(f"Genre labels:         {discovered_genres}")

    # Verify the number of discovered musical genres.
    if len(discovered_genres) != PREPROCESSING_CONFIG['expected_num_classes']:
        raise ValueError('The number of discovered genres does not match the expected dataset configuration.')

    # 2. DEFINE AUDIO DECODING FUNCTION

    # 3. DEFINE RECORDING INTEGRITY ASSESSMENT

    def inspect_audio_recording(file_path):
        """
        Inspect an original audio recording and determine its
        eligibility for subsequent preprocessing.

        Only recording metadata is returned. The decoded waveform
        is not retained after the assessment.

        Parameters
        ----------
        file_path : pathlib.Path
            Path to the original audio recording.

        Returns
        -------
        metadata : dict
            Recording metadata, integrity assessment results
            and eligibility status.
        """
        relative_path = file_path.relative_to(AUDIO_DIR)

        # Initialize the recording metadata.
        metadata = { "recording_id": relative_path.as_posix(), "filename": file_path.name,
            "relative_path": relative_path.as_posix(), "genre": relative_path.parts[0], "file_size_bytes": None,
            "decoder": None, "decode_success": False, "sample_rate": None, "channels": None, "n_samples": None,
            "duration": None, "finite_samples": None, "is_silent": None, "sample_rate_matches_target": None,
            "channel_configuration_matches_target": None, "duration_difference_seconds": None, "eligible": False,
            "exclusion_reason": None, "error_details": None }

        # Verify file accessibility.
        try:
            metadata["file_size_bytes"] = file_path.stat().st_size
            if metadata["file_size_bytes"] <= 0:
                metadata["exclusion_reason"] = "empty_file"
                return metadata
        except OSError as error:
            metadata["exclusion_reason"] = "file_access_error"
            metadata["error_details"] = str(error)
            return metadata

        # Attempt to decode the original audio recording.
        try:
            waveform, sample_rate, decoder = decode_original_audio(file_path)
            metadata["decode_success"] = True
            metadata["decoder"] = decoder
        except Exception as error:
            metadata["exclusion_reason"] = "audio_decoding_error"
            metadata["error_details"] = str(error)
            return metadata

        # Validate waveform dimensions.
        if waveform.ndim != 2:
            metadata["exclusion_reason"] = "invalid_waveform_dimensions"
            return metadata
        n_samples, n_channels = waveform.shape
        metadata["sample_rate"] = sample_rate
        metadata["channels"] = n_channels
        metadata["n_samples"] = n_samples

        # Validate the sampling rate.
        if sample_rate <= 0:
            metadata["exclusion_reason"] = "invalid_sample_rate"
            return metadata

        # Validate the waveform size.
        if n_samples <= 0 or n_channels <= 0:
            metadata["exclusion_reason"] = "empty_waveform"
            return metadata

        # Calculate the original recording duration.
        metadata["duration"] = n_samples / sample_rate

        # Check whether every waveform sample is finite.
        metadata["finite_samples"] = bool(np.isfinite(waveform).all())
        if not metadata["finite_samples"]:
            metadata["exclusion_reason"] = "non_finite_waveform"
            return metadata

        # Detect entirely silent recordings without introducing
        # an arbitrary minimum amplitude threshold.
        metadata["is_silent"] = not bool(np.any(waveform != 0))
        if metadata["is_silent"]:
            metadata["exclusion_reason"] = "entirely_silent_waveform"
            return metadata

        # Compare the original sampling rate with the target.
        metadata["sample_rate_matches_target"] = ( sample_rate == SAMPLE_RATE )

        # Compare the original channel configuration with the
        # selected mono configuration.
        metadata["channel_configuration_matches_target"] = (
            n_channels == 1 if PREPROCESSING_CONFIG['mono'] else True )

        # Record the duration difference without excluding
        # recordings that require trimming or zero padding.
        metadata["duration_difference_seconds"] = (
            metadata['duration'] - PREPROCESSING_CONFIG['recording_duration'] )

        # The recording satisfies all inclusion criteria.
        metadata["eligible"] = True
        return metadata

    # 4. EXECUTE THE AUDIO INTEGRITY ASSESSMENT

    print("\n" + "=" * 65)
    print("AUDIO INTEGRITY VERIFICATION")

    integrity_start_time = perf_counter()

    recording_records = []

    # Process recordings individually to limit memory consumption.
    for file_path in progress_bar(audio_paths, desc='Inspecting audio recordings', unit='recording'):
        recording_metadata = inspect_audio_recording(file_path)
        recording_records.append(recording_metadata)

    # Construct the complete recording inventory.
    recording_inventory_df = pd.DataFrame(recording_records)

    integrity_elapsed_time = ( perf_counter() - integrity_start_time )

    # Separate eligible and excluded recordings.
    eligible_recordings_df = (
        recording_inventory_df.loc[recording_inventory_df['eligible']].copy().reset_index(drop=True) )

    excluded_recordings_df = (
        recording_inventory_df.loc[~recording_inventory_df['eligible']].copy().reset_index(drop=True) )

    # Calculate the principal inventory counts.
    N_DISCOVERED_RECORDINGS = len(recording_inventory_df)

    N_DECODED_RECORDINGS = int(recording_inventory_df['decode_success'].sum())

    N_ELIGIBLE_RECORDINGS = len(eligible_recordings_df)

    N_EXCLUDED_RECORDINGS = len(excluded_recordings_df)

    if N_ELIGIBLE_RECORDINGS == 0:
        raise RuntimeError('No recordings satisfy the audio inclusion criteria.')

    # 5. REPORT AUDIO INTEGRITY RESULTS

    print("\n" + "=" * 65)
    print("AUDIO INTEGRITY SUMMARY")

    print(f'Discovered recordings:           {N_DISCOVERED_RECORDINGS:,}')

    print(f'Successfully decoded recordings: {N_DECODED_RECORDINGS:,}')

    print(f'Eligible recordings:             {N_ELIGIBLE_RECORDINGS:,}')

    print(f'Excluded recordings:             {N_EXCLUDED_RECORDINGS:,}')

    print(f'Recording eligibility rate:      {100 * N_ELIGIBLE_RECORDINGS / N_DISCOVERED_RECORDINGS:.2f}%')

    print(f'Execution time:                  {integrity_elapsed_time:.2f} seconds')

    print("\nRECORDING INVENTORY PREVIEW")

    display(recording_inventory_df.head(10))

    print("\nDECODING METHODS")

    display( recording_inventory_df['decoder'].fillna('decoding_failed').value_counts().rename_axis('Decoder')
        .reset_index(name="Recordings") )

    # 6. REPORT EXCLUDED RECORDINGS

    print("\n" + "=" * 65)
    print("EXCLUDED RECORDINGS")

    if N_EXCLUDED_RECORDINGS > 0:
        display( excluded_recordings_df[
                ['recording_id', 'genre', 'file_size_bytes', 'decode_success', 'exclusion_reason', 'error_details']
            ] )
        print("\nEXCLUSION REASON DISTRIBUTION")
        display(
            excluded_recordings_df['exclusion_reason'].value_counts().rename_axis('Exclusion reason').reset_index(name="Recordings")
        )

    else:
        print("No recordings were excluded.")

    # 7. VERIFY GENRE DISTRIBUTION AFTER INTEGRITY ASSESSMENT

    # Calculate genre counts before and after applying the
    # recording inclusion criteria.

    genre_integrity_summary = pd.DataFrame({ "original_recordings":
            recording_inventory_df["genre"].value_counts(), "eligible_recordings":
            eligible_recordings_df["genre"].value_counts(), "excluded_recordings":
            excluded_recordings_df["genre"].value_counts()
     }).fillna(0).astype(int).sort_index()

    # Calculate the original and eligible genre proportions.
    genre_integrity_summary["original_percentage"] = (
        genre_integrity_summary['original_recordings'] / N_DISCOVERED_RECORDINGS * 100 )

    genre_integrity_summary["eligible_percentage"] = (
        genre_integrity_summary['eligible_recordings'] / N_ELIGIBLE_RECORDINGS * 100 )

    # Calculate the eligibility rate within each musical genre.
    genre_integrity_summary["eligibility_rate"] = (
        genre_integrity_summary['eligible_recordings'] / genre_integrity_summary['original_recordings'] * 100 )

    genre_integrity_summary.index.name = "genre"

    print("\n" + "=" * 65)
    print("GENRE DISTRIBUTION AFTER INTEGRITY VERIFICATION")

    display(genre_integrity_summary.round(4))

    # 8. VERIFY AUDIO CONFIGURATION COMPATIBILITY

    print("\n" + "=" * 65)
    print("AUDIO CONFIGURATION COMPATIBILITY")

    print("\nORIGINAL SAMPLING RATE DISTRIBUTION")

    display(
        eligible_recordings_df['sample_rate'].astype(int).value_counts().sort_index().rename_axis("Sampling rate (Hz)")
        .reset_index(name="Recordings") )

    print("\nORIGINAL CHANNEL DISTRIBUTION")

    display(
        eligible_recordings_df['channels'].astype(int).value_counts().sort_index().rename_axis('Audio channels')
        .reset_index(name="Recordings") )

    # Count recordings requiring resampling.
    N_RESAMPLING_REQUIRED = int((eligible_recordings_df['sample_rate'] != SAMPLE_RATE).sum())

    # Count recordings requiring mono conversion.
    N_MONO_CONVERSION_REQUIRED = int((eligible_recordings_df['channels'] != 1).sum()) if PREPROCESSING_CONFIG["mono"] else 0

    print(f'\nRecordings requiring resampling:      {N_RESAMPLING_REQUIRED:,}')

    print(f'Recordings requiring mono conversion: {N_MONO_CONVERSION_REQUIRED:,}')

    print("\nORIGINAL RECORDING DURATION SUMMARY (SECONDS)")

    display(eligible_recordings_df['duration'].describe().to_frame('Duration (s)').round(6))

    # 9. VALIDATE RECORDING INVENTORY CONSISTENCY

    inventory_checks = { "All discovered recordings are represented": N_DISCOVERED_RECORDINGS == len(audio_paths),
        "Recording identifiers are unique": recording_inventory_df["recording_id"].is_unique,
        "Eligible and excluded counts are consistent":
            N_ELIGIBLE_RECORDINGS + N_EXCLUDED_RECORDINGS == N_DISCOVERED_RECORDINGS,
        "All eligible recordings were decoded": eligible_recordings_df["decode_success"].eq(True).all(),
        "All eligible waveforms contain finite values": eligible_recordings_df["finite_samples"].eq(True).all(),
        "No entirely silent eligible recordings": eligible_recordings_df["is_silent"].eq(False).all(),
        "All eligible recordings contain samples": eligible_recordings_df["n_samples"].gt(0).all(),
        "All eligible recordings have valid sampling rates": eligible_recordings_df["sample_rate"].gt(0).all(),
        "All eligible recordings have valid audio channels": eligible_recordings_df["channels"].gt(0).all(),
        "All eligible recordings have positive durations": eligible_recordings_df["duration"].gt(0).all(),
        "All expected genres remain represented":
            eligible_recordings_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'],
        "Excluded recordings have documented reasons": excluded_recordings_df["exclusion_reason"].notna().all(),
        "Eligible and excluded identifiers do not overlap":
            set(eligible_recordings_df['recording_id']).isdisjoint(excluded_recordings_df['recording_id']) }

    failed_inventory_checks = [check_name for check_name, result in inventory_checks.items() if not result]

    print("\n" + "=" * 65)
    print("RECORDING INVENTORY VALIDATION")

    display(pd.DataFrame(inventory_checks.items(), columns=['Validation check', 'Passed']))

    print(f'\nPassed checks: {sum(inventory_checks.values())}/{len(inventory_checks)}')

    if failed_inventory_checks:
        raise ValueError(f'Recording inventory validation failed: {failed_inventory_checks}')

    print("\nAudio inventory and integrity verification completed.")

    # ---- Source notebook code cell 8 ----
    print("\n[Preprocessing stage 8]", flush=True)
    from src.integrity import file_sha256

    # 2.4. DUPLICATE AUDIO DETECTION

    # 1. IMPORT ADDITIONAL REQUIRED LIBRARIES

    import scipy

    from scipy.signal import correlate
    from sklearn.neighbors import NearestNeighbors
    from threadpoolctl import threadpool_limits

    print("DUPLICATE AUDIO DETECTION")

    print(f"SciPy version: {scipy.__version__}")
    print(f"Eligible recordings: {len(eligible_recordings_df):,}")

    duplicate_start_time = perf_counter()

    # 2. DUPLICATE DETECTION CONFIGURATION

    # These parameters are used exclusively for duplicate
    # detection and do not modify the CNN preprocessing
    # configuration established in Section 2.2.

    DUPLICATE_CONFIG = {

        # Exact file hashing
        "hash_algorithm": "sha256", "hash_block_size": 1024 * 1024,

        # Temporary audio representation
        "sample_rate": 8000, "resample_type": "soxr_hq",

        # Local spectral descriptors
        "n_fft": 512, "win_length": 512, "hop_length": 160, "window": "hann", "n_mels": 32, "fmin": 50.0,
        "fmax": 4000.0,

        # Local descriptor configuration
        "descriptor_duration": 2.0, "descriptor_step": 1.0, "temporal_subdivisions": 10,

        # Candidate generation
        "n_neighbors": 20, "minimum_cosine_similarity": 0.90, "minimum_matching_descriptors": 2,
        "neighbor_query_batch_size": 256,

        # Waveform verification
        "minimum_overlap_seconds": 5.0, "high_confidence_correlation": 0.95, "uncertain_correlation": 0.80,

        # Numerical stability
        "epsilon": 1e-8,

        # Limit parallel numerical operations to avoid
        # excessive CPU and memory contention.
        "cpu_threads": min(8, os.cpu_count() or 1) }

    DUPLICATE_SR = DUPLICATE_CONFIG["sample_rate"]

    print("\nDUPLICATE DETECTION CONFIGURATION")

    display( pd.DataFrame(
            [{'Parameter': parameter, 'Value': str(value)} for parameter, value in DUPLICATE_CONFIG.items()] ) )

    # Calculate the number of possible recording pairs.
    N_DUPLICATE_RECORDINGS = len(eligible_recordings_df)

    N_POSSIBLE_RECORDING_PAIRS = ( N_DUPLICATE_RECORDINGS * (N_DUPLICATE_RECORDINGS - 1) // 2 )

    print(f'\nPossible recording pairs: {N_POSSIBLE_RECORDING_PAIRS:,}')

    # 3. DEFINE EXACT DUPLICATE DETECTION FUNCTIONS

    def calculate_file_hash(file_path):
        return file_sha256(file_path, DUPLICATE_CONFIG["hash_block_size"])

    def calculate_waveform_hash(waveform, sample_rate):
        """
        Calculate a deterministic SHA-256 hash of a decoded
        waveform, including its sampling rate and dimensions.
        """

        # Use a consistent little-endian float32 representation.
        waveform = np.ascontiguousarray(waveform, dtype='<f4')

        # Canonicalize signed zero values.
        waveform[waveform == 0] = 0.0

        # Include the sampling rate and waveform dimensions
        # in the hash representation.
        header = np.asarray([sample_rate, waveform.shape[0], waveform.shape[1]], dtype='<i8')
        hash_object = hashlib.sha256()
        hash_object.update(header.tobytes())
        hash_object.update(waveform.tobytes())
        return hash_object.hexdigest()

    # 4. DEFINE TEMPORARY AUDIO REPRESENTATION

    def prepare_duplicate_waveform(waveform, sample_rate):
        """
        Prepare a temporary mono waveform for duplicate
        detection.

        The original recording duration is preserved.
        No trimming or zero padding to 30 seconds is applied.
        """

        # Convert the decoded waveform to mono.
        mono_waveform = np.mean(waveform, axis=1, dtype=np.float32)

        # Resample exclusively for duplicate detection.
        if sample_rate != DUPLICATE_SR:
            mono_waveform = librosa.resample( mono_waveform, orig_sr=sample_rate, target_sr=DUPLICATE_SR,
                res_type=DUPLICATE_CONFIG["resample_type"] )
        mono_waveform = np.asarray(mono_waveform, dtype=np.float32)
        if mono_waveform.size == 0:
            raise ValueError('Empty duplicate detection waveform.')
        if not np.isfinite(mono_waveform).all():
            raise ValueError('Non-finite duplicate detection waveform.')
        return mono_waveform

    # 5. DEFINE LOCAL ACOUSTIC DESCRIPTOR EXTRACTION

    def extract_local_acoustic_descriptors(waveform):
        """
        Extract normalized local spectral descriptors from
        a temporary duplicate detection waveform.

        Returns
        -------
        descriptors : np.ndarray
            Local acoustic descriptor matrix.

        start_times : np.ndarray
            Approximate starting time of each descriptor,
            expressed in seconds.
        """
        config = DUPLICATE_CONFIG

        # Calculate the Mel power spectrogram.
        mel_spectrogram = librosa.feature.melspectrogram( y=waveform, sr=DUPLICATE_SR, n_fft=config["n_fft"],
            win_length=config["win_length"], hop_length=config["hop_length"], window=config["window"],
            center=True, pad_mode="constant", n_mels=config["n_mels"], fmin=config["fmin"], fmax=config["fmax"],
            power=2.0, htk=False, norm="slaney" )

        # Convert power values to a logarithmic representation.
        log_mel = librosa.power_to_db(mel_spectrogram, ref=1.0, amin=1e-10, top_db=80.0)

        # Convert the descriptor duration and step into
        # spectrogram frame counts.
        descriptor_frames = int(round(config['descriptor_duration'] * DUPLICATE_SR / config['hop_length']))
        descriptor_step_frames = int(round(config['descriptor_step'] * DUPLICATE_SR / config['hop_length']))
        n_subdivisions = config["temporal_subdivisions"]
        descriptors = []
        start_times = []

        # Extract local time-frequency patches.
        for start_frame in range(0, log_mel.shape[1] - descriptor_frames + 1, descriptor_step_frames):
            end_frame = start_frame + descriptor_frames
            local_patch = log_mel[:, start_frame:end_frame]

            # Divide the local patch into temporal subdivisions.
            temporal_blocks = np.array_split(local_patch, n_subdivisions, axis=1)

            # Summarize spectral energy within each subdivision.
            pooled_patch = np.stack([block.mean(axis=1) for block in temporal_blocks], axis=1)

            # Flatten the pooled time-frequency representation.
            descriptor = pooled_patch.reshape(-1)

            # Remove the overall descriptor mean.
            descriptor = descriptor - descriptor.mean()

            # Apply L2 normalization.
            descriptor_norm = np.linalg.norm(descriptor)
            if descriptor_norm <= config["epsilon"]:
                continue
            descriptor = descriptor / descriptor_norm
            if not np.isfinite(descriptor).all():
                continue
            descriptors.append(descriptor.astype(np.float32))
            start_times.append(start_frame * config['hop_length'] / DUPLICATE_SR)
        descriptor_dimension = ( config['n_mels'] * config['temporal_subdivisions'] )
        if not descriptors:
            return ( np.empty((0, descriptor_dimension), dtype=np.float32), np.empty(0, dtype=np.float32) )
        return ( np.stack(descriptors).astype(np.float32), np.asarray(start_times, dtype=np.float32) )

    # 6. CALCULATE HASHES AND EXTRACT LOCAL DESCRIPTORS

    print("\n" + "=" * 65)
    print("FILE HASHING AND ACOUSTIC DESCRIPTOR EXTRACTION")

    extraction_start_time = perf_counter()

    hash_records = []

    descriptor_blocks = []
    descriptor_recording_indices = []
    descriptor_start_times = []

    # Cache only the reduced-resolution waveforms.
    # This avoids repeatedly decoding the original audio files
    # during candidate verification.
    duplicate_waveform_cache = {}

    # Use a deterministic recording order.
    duplicate_recordings_df = ( eligible_recordings_df.sort_values('recording_id').reset_index(drop=True).copy() )

    recording_ids = ( duplicate_recordings_df['recording_id'].to_numpy() )

    recording_genres = ( duplicate_recordings_df['genre'].to_numpy() )

    with threadpool_limits(limits=DUPLICATE_CONFIG['cpu_threads']):
        for recording_index, row in progress_bar( duplicate_recordings_df.iterrows(),
            total=len(duplicate_recordings_df), desc="Extracting duplicate descriptors", unit="recording" ):
            file_path = AUDIO_DIR / row["relative_path"]

            # Calculate the original binary file hash.
            file_hash = calculate_file_hash(file_path)

            # Decode the original recording.
            waveform, sample_rate, decoder = ( decode_original_audio(file_path) )

            # Calculate the exact decoded waveform hash.
            waveform_hash = calculate_waveform_hash(waveform, sample_rate)

            # Generate the temporary reduced-resolution waveform.
            duplicate_waveform = prepare_duplicate_waveform(waveform, sample_rate)

            # Preserve the temporary waveform for verification.
            duplicate_waveform_cache[recording_index] = duplicate_waveform

            # Extract local spectral descriptors.
            descriptors, start_times = ( extract_local_acoustic_descriptors(duplicate_waveform) )
            n_descriptors = len(descriptors)

            # Preserve descriptor-to-recording relationships.
            if n_descriptors > 0:
                descriptor_blocks.append(descriptors)
                descriptor_recording_indices.extend([recording_index] * n_descriptors)
                descriptor_start_times.extend(start_times.tolist())

            # Preserve recording-level duplicate metadata.
            hash_records.append({ "recording_id": row["recording_id"], "genre": row["genre"],
                "file_sha256": file_hash, "waveform_sha256": waveform_hash, "n_local_descriptors": n_descriptors
            })

            # Release the original full-resolution waveform.
            del waveform

    # Construct the hash inventory.
    duplicate_hash_df = pd.DataFrame(hash_records)

    if not descriptor_blocks:
        raise RuntimeError('No local acoustic descriptors were extracted.')

    # Combine all local descriptors.
    acoustic_descriptors = np.concatenate(descriptor_blocks, axis=0).astype(np.float32, copy=False)

    descriptor_recording_indices = np.asarray(descriptor_recording_indices, dtype=np.int32)

    descriptor_start_times = np.asarray(descriptor_start_times, dtype=np.float32)

    # Release the individual descriptor blocks.
    del descriptor_blocks

    extraction_elapsed_time = ( perf_counter() - extraction_start_time )

    # Calculate the approximate waveform cache size.
    waveform_cache_mib = ( sum((waveform.nbytes for waveform in duplicate_waveform_cache.values())) / 1024 ** 2 )

    descriptor_memory_mib = ( acoustic_descriptors.nbytes / 1024**2 )

    print("\nACOUSTIC DESCRIPTOR EXTRACTION SUMMARY")

    print(f"Recordings processed: {len(duplicate_hash_df):,}")

    print(f'Local descriptors:    {len(acoustic_descriptors):,}')

    print(f'Descriptor dimension: {acoustic_descriptors.shape[1]}')

    print(f'Waveform cache size:  {waveform_cache_mib:.2f} MiB')

    print(f'Descriptor memory:    {descriptor_memory_mib:.2f} MiB')

    print(f'Execution time:       {extraction_elapsed_time:.2f} seconds')

    print("\nDUPLICATE HASH INVENTORY PREVIEW")

    display(duplicate_hash_df.head())

    # 7. IDENTIFY EXACT FILE AND WAVEFORM DUPLICATES

    def identify_hash_duplicate_groups(hash_df, hash_column):
        """
        Identify groups containing multiple recordings with
        identical hash values.
        """
        group_records = []
        for hash_value, group in hash_df.groupby(hash_column, sort=True):
            if len(group) < 2:
                continue
            group_records.append({ "hash_value": hash_value, "n_recordings": len(group), "recording_ids":
                    sorted(group["recording_id"].tolist()), "genres": sorted(group["genre"].unique().tolist()),
                "genre_conflict": group["genre"].nunique() > 1 })
        return pd.DataFrame( group_records,
            columns=['hash_value', 'n_recordings', 'recording_ids', 'genres', 'genre_conflict'] )

    exact_file_groups_df = identify_hash_duplicate_groups(duplicate_hash_df, 'file_sha256')

    exact_waveform_groups_df = identify_hash_duplicate_groups(duplicate_hash_df, 'waveform_sha256')

    print("\n" + "=" * 65)
    print("EXACT FILE DUPLICATE DETECTION")

    print(f"Unique file hashes: {duplicate_hash_df['file_sha256'].nunique():,}")

    print(f'Exact file duplicate groups: {len(exact_file_groups_df):,}')

    if exact_file_groups_df.empty:
        print("No exact file duplicate groups detected.")

    else:
        display(exact_file_groups_df)

    print("\n" + "=" * 65)
    print("EXACT WAVEFORM DUPLICATE DETECTION")

    print(f"Unique waveform hashes: {duplicate_hash_df['waveform_sha256'].nunique():,}")

    print(f'Exact waveform duplicate groups: {len(exact_waveform_groups_df):,}')

    if exact_waveform_groups_df.empty:
        print("No exact waveform duplicate groups detected.")

    else:
        display(exact_waveform_groups_df)

    # 8. CREATE EXACT DUPLICATE RELATIONSHIPS

    # Store exact duplicate relationships at the recording-pair
    # level. File and waveform evidence are preserved separately.

    exact_relationships = {}

    recording_id_to_index = {recording_id: index for index, recording_id in enumerate(recording_ids)}

    for duplicate_type, groups_df in [ ("exact_file", exact_file_groups_df),
        ("exact_waveform", exact_waveform_groups_df)
     ]:
        for _, group in groups_df.iterrows():
            for recording_a, recording_b in combinations(group['recording_ids'], 2):
                index_a = recording_id_to_index[recording_a]
                index_b = recording_id_to_index[recording_b]
                pair = tuple(sorted((index_a, index_b)))
                exact_relationships.setdefault(pair, set()).add(duplicate_type)

    print(f'\nUnique exact duplicate recording pairs: {len(exact_relationships):,}')

    # 9. GENERATE NEAR-DUPLICATE CANDIDATES

    print("\n" + "=" * 65)
    print("NEAR-DUPLICATE CANDIDATE GENERATION")

    candidate_start_time = perf_counter()

    # Validate descriptor normalization before cosine search.
    descriptor_norms = np.linalg.norm(acoustic_descriptors, axis=1)

    if not np.allclose(descriptor_norms, 1.0, atol=1e-05):
        raise ValueError('Local acoustic descriptors are not L2-normalized.')

    # Use brute-force cosine nearest-neighbor search.
    # Queries are processed in batches to avoid creating
    # the complete descriptor similarity matrix in memory.

    n_neighbors = min(DUPLICATE_CONFIG['n_neighbors'] + 1, len(acoustic_descriptors))

    neighbor_model = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine', algorithm='brute', n_jobs=1)

    neighbor_model.fit(acoustic_descriptors)

    candidate_evidence = {}

    batch_size = DUPLICATE_CONFIG['neighbor_query_batch_size']

    minimum_similarity = DUPLICATE_CONFIG['minimum_cosine_similarity']

    with threadpool_limits(limits=DUPLICATE_CONFIG['cpu_threads']):
        for batch_start in progress_bar( range(0, len(acoustic_descriptors), batch_size),
            desc="Searching acoustic neighbors", unit="batch" ):
            batch_end = min(batch_start + batch_size, len(acoustic_descriptors))
            distances, neighbor_indices = (
                neighbor_model.kneighbors(acoustic_descriptors[batch_start:batch_end], return_distance=True) )

            # Investigate each local descriptor and its
            # nearest acoustic neighbors.
            for local_index in range(batch_end - batch_start):
                query_index = batch_start + local_index
                query_recording = int(descriptor_recording_indices[query_index])
                for distance, neighbor_index in zip(distances[local_index], neighbor_indices[local_index]):
                    neighbor_index = int(neighbor_index)
                    neighbor_recording = int(descriptor_recording_indices[neighbor_index])

                    # Ignore descriptors from the same
                    # original recording.
                    if query_recording == neighbor_recording:
                        continue
                    similarity = float(np.clip(1.0 - distance, -1.0, 1.0))
                    if similarity < minimum_similarity:
                        continue

                    # Canonicalize the recording-pair order.
                    if query_recording < neighbor_recording:
                        pair = ( query_recording, neighbor_recording )
                        descriptor_a = query_index
                        descriptor_b = neighbor_index
                    else:
                        pair = ( neighbor_recording, query_recording )
                        descriptor_a = neighbor_index
                        descriptor_b = query_index

                    # Exact duplicates have already been
                    # established and need no further screening.
                    if pair in exact_relationships:
                        continue
                    evidence = candidate_evidence.setdefault( pair,
                        {'descriptors_a': set(), 'descriptors_b': set(), 'maximum_similarity': -1.0} )
                    evidence['descriptors_a'].add(descriptor_a)
                    evidence['descriptors_b'].add(descriptor_b)
                    evidence["maximum_similarity"] = max(evidence['maximum_similarity'], similarity)

    # Require multiple distinct matching descriptors from
    # both recordings.
    minimum_matches = DUPLICATE_CONFIG['minimum_matching_descriptors']

    candidate_records = []

    for pair, evidence in candidate_evidence.items():
        n_matches_a = len(evidence["descriptors_a"])
        n_matches_b = len(evidence["descriptors_b"])
        if min(n_matches_a, n_matches_b) < minimum_matches:
            continue
        index_a, index_b = pair
        candidate_records.append({ "recording_index_a": index_a, "recording_index_b": index_b,
            "recording_id_a": recording_ids[index_a], "recording_id_b": recording_ids[index_b],
            "genre_a": recording_genres[index_a], "genre_b": recording_genres[index_b],
            "matching_descriptors_a": n_matches_a, "matching_descriptors_b": n_matches_b,
            "maximum_cosine_similarity": evidence["maximum_similarity"] })

    candidate_columns = [ "recording_index_a", "recording_index_b", "recording_id_a", "recording_id_b", "genre_a",
        "genre_b", "matching_descriptors_a", "matching_descriptors_b", "maximum_cosine_similarity"
     ]

    near_duplicate_candidates_df = pd.DataFrame(candidate_records, columns=candidate_columns)

    near_duplicate_candidates_df = ( near_duplicate_candidates_df.sort_values(
            ['maximum_cosine_similarity', 'recording_id_a', 'recording_id_b'], ascending=[False, True, True] )
        .reset_index(drop=True) )

    candidate_elapsed_time = ( perf_counter() - candidate_start_time )

    N_CANDIDATE_PAIRS = len(near_duplicate_candidates_df)

    candidate_percentage = ( 100 * N_CANDIDATE_PAIRS / max(N_POSSIBLE_RECORDING_PAIRS, 1) )

    print("\nCANDIDATE GENERATION SUMMARY")

    print(f'Pairs with initial acoustic evidence: {len(candidate_evidence):,}')

    print(f'Candidate pairs requiring verification: {N_CANDIDATE_PAIRS:,}')

    print(f'Percentage of possible recording pairs: {candidate_percentage:.4f}%')

    print(f'Candidate generation execution time: {candidate_elapsed_time:.2f} seconds')

    print("\nTOP ACOUSTIC SIMILARITY CANDIDATES")

    display(near_duplicate_candidates_df.head(20))

    # Release candidate evidence and nearest-neighbor model.
    del candidate_evidence
    del neighbor_model

    # 10. DEFINE NORMALIZED WAVEFORM CROSS-CORRELATION

    def verify_waveform_similarity(waveform_a, waveform_b):
        """
        Investigate temporal alignment and overlapping waveform
        similarity using FFT-based normalized cross-correlation.

        The strongest alignment is selected using overlap-specific
        Pearson correlation, accounting for both local signal means
        and local signal energies.
        """
        epsilon = DUPLICATE_CONFIG["epsilon"]
        minimum_overlap = int(round(DUPLICATE_CONFIG['minimum_overlap_seconds'] * DUPLICATE_SR))

        # Use float64 for numerical stability during correlation
        # and cumulative energy calculations.
        x = np.asarray(waveform_a, dtype=np.float64)
        y = np.asarray(waveform_b, dtype=np.float64)
        n_x = len(x)
        n_y = len(y)
        if min(n_x, n_y) < minimum_overlap:
            return { "lag_samples": None, "lag_seconds": None, "overlap_samples": 0, "overlap_seconds": 0.0,
                "overlap_fraction_a": 0.0, "overlap_fraction_b": 0.0, "pearson_correlation": np.nan,
                "absolute_correlation": np.nan }

        # Calculate cross-correlation for all temporal lags.
        cross_products = correlate(x, y, mode='full', method='fft')
        lags = np.arange(-(n_y - 1), n_x, dtype=np.int64)

        # For each lag, determine the corresponding overlapping
        # sample intervals in both waveforms.
        x_start = np.maximum(lags, 0)
        y_start = np.maximum(-lags, 0)
        overlap_lengths = np.minimum(n_x - x_start, n_y - y_start)
        valid = overlap_lengths >= minimum_overlap
        valid_lags = lags[valid]
        x_start = x_start[valid]
        y_start = y_start[valid]
        overlap_lengths = overlap_lengths[valid]
        x_end = x_start + overlap_lengths
        y_end = y_start + overlap_lengths
        cross_products = cross_products[valid]

        # Cumulative sums provide efficient overlap-specific
        # means and energies without repeatedly slicing signals.
        x_sum = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
        y_sum = np.concatenate(([0.0], np.cumsum(y, dtype=np.float64)))
        x_energy = np.concatenate(([0.0], np.cumsum(x * x, dtype=np.float64)))
        y_energy = np.concatenate(([0.0], np.cumsum(y * y, dtype=np.float64)))
        local_sum_x = ( x_sum[x_end] - x_sum[x_start] )
        local_sum_y = ( y_sum[y_end] - y_sum[y_start] )
        local_energy_x = ( x_energy[x_end] - x_energy[x_start] )
        local_energy_y = ( y_energy[y_end] - y_energy[y_start] )

        # Calculate mean-centered covariance numerators.
        covariance = ( cross_products - local_sum_x * local_sum_y / overlap_lengths )

        # Calculate mean-centered signal energies.
        centered_energy_x = np.maximum(local_energy_x - local_sum_x ** 2 / overlap_lengths, 0.0)
        centered_energy_y = np.maximum(local_energy_y - local_sum_y ** 2 / overlap_lengths, 0.0)
        denominator = np.sqrt(centered_energy_x * centered_energy_y)
        normalized_correlation = np.divide( covariance, denominator, out=np.zeros_like(covariance),
            where=denominator > epsilon )
        normalized_correlation = np.clip(normalized_correlation, -1.0, 1.0)

        # Identify the strongest absolute correlation.
        best_index = int(np.argmax(np.abs(normalized_correlation)))
        best_lag = int(valid_lags[best_index])
        best_overlap = int(overlap_lengths[best_index])
        best_x_start = int(x_start[best_index])
        best_y_start = int(y_start[best_index])

        # Explicitly recover the strongest overlapping regions.
        aligned_x = x[best_x_start:best_x_start + best_overlap]
        aligned_y = y[best_y_start:best_y_start + best_overlap]

        # Recalculate Pearson correlation directly on the
        # selected waveform alignment.
        aligned_x = aligned_x - aligned_x.mean()
        aligned_y = aligned_y - aligned_y.mean()
        direct_denominator = ( np.linalg.norm(aligned_x) * np.linalg.norm(aligned_y) )
        if direct_denominator <= epsilon:
            pearson_correlation = 0.0
        else:
            pearson_correlation = float(np.clip(np.dot(aligned_x, aligned_y) / direct_denominator, -1.0, 1.0))
        return { "lag_samples": best_lag, "lag_seconds": best_lag / DUPLICATE_SR, "overlap_samples": best_overlap,
            "overlap_seconds": best_overlap / DUPLICATE_SR, "overlap_fraction_a": best_overlap / n_x,
            "overlap_fraction_b": best_overlap / n_y, "pearson_correlation": pearson_correlation,
            "absolute_correlation": abs(pearson_correlation) }

    # 11. VALIDATE THE WAVEFORM VERIFICATION FUNCTION

    print("\n" + "=" * 65)
    print("SYNTHETIC CORRELATION VALIDATION")

    # Use synthetic signals to verify the behavior of the
    # correlation implementation independently of the dataset.

    synthetic_rng = np.random.default_rng(RANDOM_SEED)

    synthetic_signal = synthetic_rng.normal(size=10 * DUPLICATE_SR).astype(np.float32)

    # Test an identical waveform.
    identical_test = verify_waveform_similarity(synthetic_signal, synthetic_signal)

    # Test amplitude scaling.
    scaled_test = verify_waveform_similarity(synthetic_signal, synthetic_signal * 0.5)

    # Test waveform polarity inversion.
    inverted_test = verify_waveform_similarity(synthetic_signal, -synthetic_signal)

    # Test a temporally shifted excerpt.
    shift_samples = DUPLICATE_SR

    shifted_test = verify_waveform_similarity(synthetic_signal, synthetic_signal[shift_samples:])

    # Test unrelated random signals.
    unrelated_signal = synthetic_rng.normal(size=len(synthetic_signal)).astype(np.float32)

    unrelated_test = verify_waveform_similarity(synthetic_signal, unrelated_signal)

    correlation_function_checks = { "Identical waveform correlation":
            identical_test["absolute_correlation"] > 0.999, "Amplitude scaling invariance":
            scaled_test["absolute_correlation"] > 0.999, "Polarity inversion detection":
            inverted_test["pearson_correlation"] < -0.999, "Temporal displacement detection":
            abs(shifted_test['lag_samples'] - shift_samples) <= 1, "Overlapping waveform correlation":
            shifted_test["absolute_correlation"] > 0.999, "Unrelated random signal rejection":
            unrelated_test["absolute_correlation"] < 0.80
     }

    display(pd.DataFrame(correlation_function_checks.items(), columns=['Validation check', 'Passed']))

    if not all(correlation_function_checks.values()):
        raise RuntimeError('Synthetic waveform correlation validation failed.')

    print( f"Passed synthetic checks: " f"{sum(correlation_function_checks.values())}/"
        f"{len(correlation_function_checks)}" )

    # Release synthetic waveform arrays.
    del synthetic_signal
    del unrelated_signal

    # 12. VERIFY NEAR-DUPLICATE CANDIDATES

    print("\n" + "=" * 65)
    print("NEAR-DUPLICATE WAVEFORM VERIFICATION")

    verification_start_time = perf_counter()

    verification_records = []

    with threadpool_limits(limits=DUPLICATE_CONFIG['cpu_threads']):
        for _, candidate in progress_bar( near_duplicate_candidates_df.iterrows(), total=N_CANDIDATE_PAIRS,
            desc="Verifying candidate waveforms", unit="pair" ):
            index_a = int(candidate['recording_index_a'])
            index_b = int(candidate['recording_index_b'])

            # Retrieve the temporary reduced-resolution signals.
            waveform_a = duplicate_waveform_cache[index_a]
            waveform_b = duplicate_waveform_cache[index_b]

            # Estimate temporal alignment and waveform similarity.
            verification = verify_waveform_similarity(waveform_a, waveform_b)
            correlation_value = verification['absolute_correlation']
            overlap_seconds = verification['overlap_seconds']

            # Assign an operational confidence category.
            if ( np.isfinite(correlation_value) and overlap_seconds >= DUPLICATE_CONFIG['minimum_overlap_seconds']
                and correlation_value >= DUPLICATE_CONFIG['high_confidence_correlation'] ):
                match_status = "high_confidence_match"
            elif ( np.isfinite(correlation_value)
                and overlap_seconds >= DUPLICATE_CONFIG['minimum_overlap_seconds']
                and correlation_value >= DUPLICATE_CONFIG['uncertain_correlation'] ):
                match_status = "uncertain_match"
            else:
                match_status = "not_confirmed"
            verification_records.append({ **candidate.to_dict(), **verification, "match_status": match_status,
                "genre_conflict": candidate["genre_a"] != candidate["genre_b"] })

    verification_columns = candidate_columns + [ "lag_samples", "lag_seconds", "overlap_samples",
        "overlap_seconds", "overlap_fraction_a", "overlap_fraction_b", "pearson_correlation",
        "absolute_correlation", "match_status", "genre_conflict"
     ]

    near_duplicate_verification_df = pd.DataFrame(verification_records, columns=verification_columns)

    near_duplicate_verification_df = (
        near_duplicate_verification_df.sort_values('absolute_correlation', ascending=False).reset_index(drop=True)
    )

    verification_elapsed_time = ( perf_counter() - verification_start_time )

    # Separate the different confidence categories.
    high_confidence_matches_df = ( near_duplicate_verification_df.loc[
            near_duplicate_verification_df['match_status'] == 'high_confidence_match' ] .copy()
        .reset_index(drop=True) )

    uncertain_matches_df = (
        near_duplicate_verification_df.loc[near_duplicate_verification_df['match_status'] == 'uncertain_match'].copy()
        .reset_index(drop=True) )

    not_confirmed_matches_df = (
        near_duplicate_verification_df.loc[near_duplicate_verification_df['match_status'] == 'not_confirmed'].copy()
        .reset_index(drop=True) )

    print("\nWAVEFORM VERIFICATION SUMMARY")

    print(f'Candidate pairs verified: {len(near_duplicate_verification_df):,}')

    print(f'High-confidence matches:  {len(high_confidence_matches_df):,}')

    print(f'Uncertain matches:        {len(uncertain_matches_df):,}')

    print(f'Unconfirmed candidates:   {len(not_confirmed_matches_df):,}')

    print(f'Verification time:        {verification_elapsed_time:.2f} seconds')

    # 13. REPORT POTENTIAL NEAR-DUPLICATE RELATIONSHIPS

    match_display_columns = [ "recording_id_a", "recording_id_b", "genre_a", "genre_b",
        "maximum_cosine_similarity", "lag_seconds", "overlap_seconds", "overlap_fraction_a", "overlap_fraction_b",
        "pearson_correlation", "absolute_correlation", "genre_conflict"
     ]

    print("\n" + "=" * 65)
    print("HIGH-CONFIDENCE WAVEFORM MATCHES")

    if high_confidence_matches_df.empty:
        print("No high-confidence waveform matches detected.")

    else:
        display(high_confidence_matches_df[match_display_columns].round(6))

    print("\n" + "=" * 65)
    print("UNCERTAIN WAVEFORM MATCHES")

    if uncertain_matches_df.empty:
        print("No uncertain waveform matches detected.")

    else:
        display(uncertain_matches_df[match_display_columns].round(6))

    print("\n" + "=" * 65)
    print("STRONGEST UNCONFIRMED CANDIDATES")

    if not_confirmed_matches_df.empty:
        print("No unconfirmed candidates.")

    else:
        display(not_confirmed_matches_df[match_display_columns].head(10).round(6))

    # 14. CONSOLIDATE DUPLICATE RELATIONSHIPS

    # Create a unified recording-pair table containing exact,
    # high-confidence and uncertain relationships.
    #
    # No recordings are removed during this section.

    relationship_records = []

    for pair, evidence_types in sorted(exact_relationships.items()):
        index_a, index_b = pair
        relationship_records.append({ "recording_id_a": recording_ids[index_a],
            "recording_id_b": recording_ids[index_b], "genre_a": recording_genres[index_a],
            "genre_b": recording_genres[index_b], "exact_file_match": "exact_file" in evidence_types,
            "exact_waveform_match": "exact_waveform" in evidence_types, "maximum_cosine_similarity": np.nan,
            "absolute_correlation": np.nan, "lag_seconds": np.nan, "overlap_seconds": np.nan,
            "relationship_type": "exact_duplicate", "genre_conflict":
                recording_genres[index_a] != recording_genres[index_b] })

    # Include high-confidence and uncertain waveform matches.
    for matches_df, relationship_type in [ ( high_confidence_matches_df, "high_confidence_waveform_match" ), (
            uncertain_matches_df, "uncertain_waveform_match" )
     ]:
        for _, row in matches_df.iterrows():
            relationship_records.append({ "recording_id_a": row["recording_id_a"],
                "recording_id_b": row["recording_id_b"], "genre_a": row["genre_a"], "genre_b": row["genre_b"],
                "exact_file_match": False, "exact_waveform_match": False, "maximum_cosine_similarity":
                    row["maximum_cosine_similarity"], "absolute_correlation": row["absolute_correlation"],
                "lag_seconds": row["lag_seconds"], "overlap_seconds": row["overlap_seconds"],
                "relationship_type": relationship_type, "genre_conflict": bool(row["genre_conflict"]) })

    relationship_columns = [ "recording_id_a", "recording_id_b", "genre_a", "genre_b", "exact_file_match",
        "exact_waveform_match", "maximum_cosine_similarity", "absolute_correlation", "lag_seconds",
        "overlap_seconds", "relationship_type", "genre_conflict"
     ]

    duplicate_relationships_df = pd.DataFrame(relationship_records, columns=relationship_columns)

    duplicate_relationships_df = (
        duplicate_relationships_df.sort_values(['relationship_type', 'recording_id_a', 'recording_id_b'])
        .reset_index(drop=True) )

    conflicting_genre_relationships_df = (
        duplicate_relationships_df.loc[duplicate_relationships_df['genre_conflict'].astype(bool)].copy().reset_index(drop=True)
    )

    print("\n" + "=" * 65)
    print("CONSOLIDATED DUPLICATE RELATIONSHIPS")

    print(f'Documented recording relationships: {len(duplicate_relationships_df):,}')

    print(f'Relationships with conflicting genres: {len(conflicting_genre_relationships_df):,}')

    if duplicate_relationships_df.empty:
        print("No duplicate relationships documented.")

    else:
        display(duplicate_relationships_df.round(6))

    print("\nCONFLICTING GENRE RELATIONSHIPS")

    if conflicting_genre_relationships_df.empty:
        print("No conflicting genre relationships detected.")

    else:
        display(conflicting_genre_relationships_df.round(6))

    # 15. VISUALIZE DUPLICATE SCREENING RESULTS

    if not near_duplicate_verification_df.empty:

        # Visualize the distribution of verified waveform
        # correlation values.
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.hist( near_duplicate_verification_df['absolute_correlation'].dropna(), bins=np.linspace(0, 1, 41),
            color="steelblue", edgecolor="white" )
        ax.axvline( DUPLICATE_CONFIG["uncertain_correlation"], color="darkorange", linestyle="--", linewidth=2,
            label="Uncertain match threshold" )
        ax.axvline( DUPLICATE_CONFIG['high_confidence_correlation'], color="darkgreen", linestyle="--",
            linewidth=2, label="High-confidence match threshold" )
        ax.set_title('Distribution of Candidate Waveform Correlations')
        ax.set_xlabel('Absolute Pearson correlation coefficient')
        ax.set_ylabel("Number of candidate recording pairs")
        ax.set_xlim(0, 1.01)
        ax.legend()
        plt.tight_layout()
        save_current_figure()

        # Compare acoustic screening similarity with the
        # subsequent waveform verification results.
        fig, ax = plt.subplots(figsize=(9, 6))
        status_colors = { "not_confirmed": "steelblue", "uncertain_match": "darkorange",
            "high_confidence_match": "darkgreen" }
        for status, color in status_colors.items():
            status_df = (
                near_duplicate_verification_df.loc[near_duplicate_verification_df['match_status'] == status] )
            if status_df.empty:
                continue
            ax.scatter( status_df["maximum_cosine_similarity"], status_df["absolute_correlation"], color=color,
                alpha=0.65, s=30, label=status.replace("_", " ").title() )
        ax.axhline(DUPLICATE_CONFIG['uncertain_correlation'], color='darkorange', linestyle='--', alpha=0.8)
        ax.axhline(DUPLICATE_CONFIG['high_confidence_correlation'], color='darkgreen', linestyle='--', alpha=0.8)
        ax.set_title('Acoustic Screening versus Waveform Verification')
        ax.set_xlabel('Maximum local descriptor cosine similarity')
        ax.set_ylabel('Absolute waveform Pearson correlation')
        ax.set_xlim(DUPLICATE_CONFIG['minimum_cosine_similarity'] - 0.005, 1.005)
        ax.set_ylim(0, 1.02)
        ax.legend()
        plt.tight_layout()
        save_current_figure()

    # 16. VALIDATE DUPLICATE DETECTION RESULTS

    eligible_recording_ids = set(eligible_recordings_df['recording_id'])

    relationship_recording_ids = (
        set(duplicate_relationships_df['recording_id_a']) | set(duplicate_relationships_df['recording_id_b'])
     )

    duplicate_detection_checks = { "All eligible recordings have hash metadata":
            len(duplicate_hash_df) == len(eligible_recordings_df),
        "Hash inventory contains unique recording identifiers": duplicate_hash_df["recording_id"].is_unique,
        "Hash inventory matches eligible recording identifiers":
            set(duplicate_hash_df['recording_id']) == eligible_recording_ids,
        "All file hashes have valid SHA-256 length":
            duplicate_hash_df['file_sha256'].str.fullmatch('[0-9a-f]{64}').all(),
        "All waveform hashes have valid SHA-256 length":
            duplicate_hash_df['waveform_sha256'].str.fullmatch('[0-9a-f]{64}').all(),
        "Descriptor counts match descriptor matrix":
            duplicate_hash_df['n_local_descriptors'].sum() == len(acoustic_descriptors),
        "Descriptor metadata lengths are consistent":
            len(acoustic_descriptors) == len(descriptor_recording_indices) == len(descriptor_start_times),
        "All acoustic descriptors contain finite values": np.isfinite(acoustic_descriptors).all(),
        "All acoustic descriptors are L2-normalized": np.allclose(descriptor_norms, 1.0, atol=1e-05),
        "Every screened candidate was verified": len(near_duplicate_verification_df) == N_CANDIDATE_PAIRS,
        "Candidate recording pairs are unique":
            not near_duplicate_candidates_df.duplicated(subset=['recording_id_a', 'recording_id_b']).any(),
        "Verification categories account for all candidates": (
                len(high_confidence_matches_df) + len(uncertain_matches_df) + len(not_confirmed_matches_df)
            ) == N_CANDIDATE_PAIRS, "High-confidence matches satisfy correlation threshold":
            high_confidence_matches_df['absolute_correlation'].ge(DUPLICATE_CONFIG['high_confidence_correlation']).all(),
        "High-confidence matches satisfy minimum overlap":
            high_confidence_matches_df['overlap_seconds'].ge(DUPLICATE_CONFIG['minimum_overlap_seconds']).all(),
        "All documented relationships reference eligible recordings":
            relationship_recording_ids.issubset(eligible_recording_ids), "No recording is related to itself":
            duplicate_relationships_df['recording_id_a'].ne(duplicate_relationships_df['recording_id_b']).all(),
        "Documented recording pairs are unique":
            not duplicate_relationships_df.duplicated(subset=['recording_id_a', 'recording_id_b']).any(),
        "No recordings were removed during duplicate detection":
            len(eligible_recordings_df) == N_ELIGIBLE_RECORDINGS
     }

    failed_duplicate_checks = [ check_name for check_name, result in duplicate_detection_checks.items()
        if not result
     ]

    print("\n" + "=" * 65)
    print("DUPLICATE DETECTION VALIDATION")

    display(pd.DataFrame(duplicate_detection_checks.items(), columns=['Validation check', 'Passed']))

    print(f'\nPassed checks: {sum(duplicate_detection_checks.values())}/{len(duplicate_detection_checks)}')

    if failed_duplicate_checks:
        raise ValueError(f'Duplicate detection validation failed: {failed_duplicate_checks}')

    # 17. FINAL DUPLICATE DETECTION SUMMARY

    duplicate_elapsed_time = ( perf_counter() - duplicate_start_time )

    duplicate_detection_summary = { "eligible_recordings": N_DUPLICATE_RECORDINGS, "possible_recording_pairs":
            N_POSSIBLE_RECORDING_PAIRS, "unique_file_hashes": duplicate_hash_df["file_sha256"].nunique(),
        "exact_file_duplicate_groups": len(exact_file_groups_df), "unique_waveform_hashes":
            duplicate_hash_df["waveform_sha256"].nunique(), "exact_waveform_duplicate_groups":
            len(exact_waveform_groups_df), "unique_exact_duplicate_pairs": len(exact_relationships),
        "local_acoustic_descriptors": len(acoustic_descriptors), "recordings_without_local_descriptors":
            int(duplicate_hash_df['n_local_descriptors'].eq(0).sum()), "near_duplicate_candidate_pairs":
            N_CANDIDATE_PAIRS, "high_confidence_waveform_matches": len(high_confidence_matches_df),
        "uncertain_waveform_matches": len(uncertain_matches_df), "unconfirmed_candidates":
            len(not_confirmed_matches_df), "documented_recording_relationships": len(duplicate_relationships_df),
        "conflicting_genre_relationships": len(conflicting_genre_relationships_df),
        "descriptor_extraction_seconds": round(extraction_elapsed_time, 2), "candidate_generation_seconds":
            round(candidate_elapsed_time, 2), "waveform_verification_seconds":
            round(verification_elapsed_time, 2), "total_execution_seconds": round(duplicate_elapsed_time, 2)
     }

    print("\n" + "=" * 65)
    print("FINAL DUPLICATE DETECTION SUMMARY")

    display( pd.DataFrame(
            [{'Metric': metric, 'Value': str(value)} for metric, value in duplicate_detection_summary.items()] ) )

    # 18. RELEASE TEMPORARY AUDIO REPRESENTATIONS

    # Preserve all recording-level results while releasing
    # temporary waveforms and local descriptors from memory.

    del duplicate_waveform_cache
    del acoustic_descriptors
    del descriptor_recording_indices
    del descriptor_start_times
    del descriptor_norms

    import gc

    gc.collect()

    print("\nTemporary acoustic representations released.")

    print("\nDuplicate audio detection completed successfully.")

    print('No recordings have been removed at this stage.')

    # ---- Source notebook code cell 11 ----
    print("\n[Preprocessing stage 11]", flush=True)
    # 2.5. RECORDING-LEVEL GROUPING AND DATASET PARTITIONING

    from collections import defaultdict

    # Start the execution timer.
    partitioning_start_time = perf_counter()

    print("RECORDING-LEVEL GROUPING AND DATASET PARTITIONING")

    # 2.5.1. CURATION AND PARTITIONING CONFIGURATION

    CURATION_CONFIG = { "remove_same_genre_exact_duplicates": True, "remove_high_confidence_duplicates": True,
        "exclude_conflicting_redundant_components": True, "group_uncertain_matches": True,
        "group_additional_precautionary_matches": True,
        "representative_selection": ['minimum_absolute_duration_difference', 'lexicographical_recording_id'],
        "holdout_candidate_n_splits": [6, 7], "holdout_candidate_seeds": 10, "holdout_size_error_weight": 1.0,
        "holdout_class_error_weight": 1.0, "random_seed": RANDOM_SEED }

    # These relationships were identified during the interpretation
    # of the duplicate detection results in Section 2.4.
    #
    # They are precautionary grouping relationships, not confirmed
    # duplicate relationships.

    PRECAUTIONARY_RELATIONSHIPS = [ { "recording_id_a": "disco/disco.00051.wav",
            "recording_id_b": "disco/disco.00070.wav", "reason": ( "Substantial waveform correlation over nearly "
                "complete temporal overlap" ) }, { "recording_id_a": "reggae/reggae.00073.wav",
            "recording_id_b": "reggae/reggae.00074.wav", "reason": (
                "Extremely high local acoustic descriptor similarity " "with substantial waveform correlation" ) }
    ]

    print("\nCURATION CONFIGURATION")

    display(pd.DataFrame(CURATION_CONFIG.items(), columns=['Parameter', 'Value']))

    # 2.5.2. INPUT METADATA PREPARATION

    # Preserve the original inventory from Section 2.3.
    # No original audio files or previous DataFrames are modified.

    recording_curation_df = ( recording_inventory_df.copy().sort_values('recording_id').reset_index(drop=True) )

    # Preserve the original eligibility decision.
    recording_curation_df["integrity_eligible"] = ( recording_curation_df["eligible"].astype(bool) )

    eligible_ids = set(recording_curation_df.loc[recording_curation_df['integrity_eligible'], 'recording_id'])

    recording_lookup = ( recording_curation_df.set_index('recording_id') )

    # Preserve the consolidated duplicate relationships.
    grouping_relationships_df = ( duplicate_relationships_df.copy() )

    grouping_relationships_df["grouping_reason"] = ( grouping_relationships_df["relationship_type"] )

    grouping_relationships_df["is_precautionary"] = False

    # Verify that every documented relationship references
    # recordings that passed the audio integrity assessment.

    relationship_ids = (
        set(grouping_relationships_df['recording_id_a']) | set(grouping_relationships_df['recording_id_b']) )

    assert relationship_ids.issubset(eligible_ids), ( "Duplicate relationships reference ineligible recordings." )

    print("\nINPUT METADATA SUMMARY")
    print(f'Original recordings: {len(recording_curation_df):,}')
    print(f'Integrity-eligible recordings: {len(eligible_ids):,}')
    print(f'Documented duplicate relationships: {len(grouping_relationships_df):,}')

    # 2.5.3. ADDITIONAL PRECAUTIONARY GROUPING RELATIONSHIPS

    precautionary_rows = []

    if CURATION_CONFIG["group_additional_precautionary_matches"]:
        for relationship in PRECAUTIONARY_RELATIONSHIPS:
            recording_a = relationship["recording_id_a"]
            recording_b = relationship["recording_id_b"]
            assert recording_a in eligible_ids
            assert recording_b in eligible_ids

            # Retrieve the original verification results rather
            # than manually reproducing numerical measurements.
            candidate_mask = ( ( near_duplicate_verification_df['recording_id_a'] == recording_a ) & (
                    near_duplicate_verification_df['recording_id_b'] == recording_b ) ) | ( (
                    near_duplicate_verification_df['recording_id_a'] == recording_b ) & (
                    near_duplicate_verification_df['recording_id_b'] == recording_a ) )
            candidate_rows = near_duplicate_verification_df.loc[candidate_mask]
            if len(candidate_rows) != 1:
                raise ValueError(f'Expected exactly one verification result for {recording_a} and {recording_b}.')
            candidate = candidate_rows.iloc[0]
            genre_a = recording_lookup.loc[recording_a, 'genre']
            genre_b = recording_lookup.loc[recording_b, 'genre']
            precautionary_rows.append({ "recording_id_a": recording_a, "recording_id_b": recording_b,
                "genre_a": genre_a, "genre_b": genre_b, "exact_file_match": False, "exact_waveform_match": False,
                "maximum_cosine_similarity": candidate['maximum_cosine_similarity'],
                "absolute_correlation": candidate['absolute_correlation'],
                "lag_seconds": candidate["lag_seconds"], "overlap_seconds": candidate["overlap_seconds"],
                "relationship_type": "precautionary_grouping", "genre_conflict": genre_a != genre_b,
                "grouping_reason": relationship["reason"], "is_precautionary": True })

    precautionary_relationships_df = pd.DataFrame(precautionary_rows)

    if not precautionary_relationships_df.empty:
        grouping_relationships_df = pd.concat( [grouping_relationships_df, precautionary_relationships_df],
            ignore_index=True )

    print("\n" + "=" * 65)
    print("PRECAUTIONARY GROUPING RELATIONSHIPS")

    print(f'Additional precautionary relationships: {len(precautionary_relationships_df)}')

    if not precautionary_relationships_df.empty:
        display( precautionary_relationships_df[ [ "recording_id_a", "recording_id_b",
                    "maximum_cosine_similarity", "absolute_correlation", "overlap_seconds", "grouping_reason" ] ]
        )

    print('\nPrecautionary relationships will be used for grouping but not for automatic recording removal.')

    # 2.5.4. UNION-FIND IMPLEMENTATION

    class UnionFind:
        """
        Construct disjoint connected components from recording
        relationships.

        Path compression and union by rank are used to efficiently
        maintain connected recording groups.
        """

        def __init__(self, elements):
            self.parent = {element: element for element in elements}
            self.rank = {element: 0 for element in elements}

        def find(self, element):
            """
            Return the representative root of an element.
            """
            if self.parent[element] != element:
                self.parent[element] = self.find(self.parent[element])
            return self.parent[element]

        def union(self, element_a, element_b):
            """
            Merge the components containing two elements.
            """
            root_a = self.find(element_a)
            root_b = self.find(element_b)
            if root_a == root_b:
                return
            if self.rank[root_a] < self.rank[root_b]:
                self.parent[root_a] = root_b
            elif self.rank[root_a] > self.rank[root_b]:
                self.parent[root_b] = root_a
            else:
                self.parent[root_b] = root_a
                self.rank[root_a] += 1

        def components(self):
            """
            Return deterministically ordered connected components.
            """
            component_dictionary = defaultdict(list)
            for element in sorted(self.parent):
                root = self.find(element)
                component_dictionary[root].append(element)
            return sorted( [sorted(members) for members in component_dictionary.values()],
                key=lambda members: members[0] )

    # Validate the transitive grouping mechanism independently.

    synthetic_union_find = UnionFind(['A', 'B', 'C', 'D'])

    synthetic_union_find.union("A", "B")
    synthetic_union_find.union("B", "C")

    assert synthetic_union_find.find('A') == synthetic_union_find.find('C')

    assert synthetic_union_find.find('A') != synthetic_union_find.find('D')

    assert synthetic_union_find.components() == [['A', 'B', 'C'], ['D']]

    print("\nUnion-Find synthetic validation passed.")

    # 2.5.5. REDUNDANCY AND ACOUSTIC GROUP CONSTRUCTION

    redundancy_graph = UnionFind(sorted(eligible_ids))

    acoustic_grouping_graph = UnionFind(sorted(eligible_ids))

    redundancy_relationship_types = set()

    if CURATION_CONFIG["remove_same_genre_exact_duplicates"]:
        redundancy_relationship_types.add('exact_duplicate')

    if CURATION_CONFIG["remove_high_confidence_duplicates"]:
        redundancy_relationship_types.add('high_confidence_waveform_match')

    grouping_relationship_types = {'exact_duplicate', 'high_confidence_waveform_match'}

    if CURATION_CONFIG["group_uncertain_matches"]:
        grouping_relationship_types.add('uncertain_waveform_match')

    if CURATION_CONFIG["group_additional_precautionary_matches"]:
        grouping_relationship_types.add('precautionary_grouping')

    # Construct both graphs before excluding redundant recordings.

    for relationship in grouping_relationships_df.itertuples(index=False):
        recording_a = relationship.recording_id_a
        recording_b = relationship.recording_id_b
        relationship_type = relationship.relationship_type
        if relationship_type in redundancy_relationship_types:
            redundancy_graph.union(recording_a, recording_b)
        if relationship_type in grouping_relationship_types:
            acoustic_grouping_graph.union(recording_a, recording_b)

    redundancy_components = redundancy_graph.components()

    acoustic_components = acoustic_grouping_graph.components()

    # Assign stable component identifiers.

    redundancy_component_mapping = {}
    acoustic_group_mapping = {}

    for component_index, members in enumerate(redundancy_components):
        component_id = f"RED_{component_index:04d}"
        for recording_id in members:
            redundancy_component_mapping[recording_id] = component_id

    for group_index, members in enumerate(acoustic_components):
        group_id = f"GRP_{group_index:04d}"
        for recording_id in members:
            acoustic_group_mapping[recording_id] = group_id

    recording_curation_df["redundancy_component_id"] = (
        recording_curation_df['recording_id'].map(redundancy_component_mapping) )

    recording_curation_df["acoustic_group_id"] = (
        recording_curation_df['recording_id'].map(acoustic_group_mapping) )

    print("\n" + "=" * 65)
    print("CONNECTED COMPONENT CONSTRUCTION")

    print(f'Redundancy components: {len(redundancy_components):,}')

    print(f'Non-singleton redundancy components: {sum((len(c) > 1 for c in redundancy_components)):,}')

    print(f'Original acoustic groups: {len(acoustic_components):,}')

    print(f'Non-singleton acoustic groups: {sum((len(c) > 1 for c in acoustic_components)):,}')

    print(f'Largest original acoustic group: {max(map(len, acoustic_components))} recordings')

    # 2.5.6. DATASET CURATION AND REPRESENTATIVE SELECTION

    # Initialize curation metadata.
    #
    # Recordings excluded during the integrity assessment remain
    # represented in the complete inventory.

    recording_curation_df["retained_for_modeling"] = ( recording_curation_df["integrity_eligible"] )

    recording_curation_df["curation_status"] = np.where( recording_curation_df["integrity_eligible"],
        "retained_unique", "excluded_integrity" )

    recording_curation_df["curation_reason"] = ( recording_curation_df['exclusion_reason'].astype(object) )

    recording_curation_df["representative_recording_id"] = (
        recording_curation_df['recording_id'].where(recording_curation_df['integrity_eligible'], None) )

    curation_decisions = []

    # Use an indexed DataFrame for efficient recording updates.

    recording_curation_df = ( recording_curation_df.set_index('recording_id', drop=False) )

    for members in redundancy_components:
        if len(members) == 1:
            continue
        component_metadata = recording_curation_df.loc[members].copy()
        component_genres = sorted(component_metadata['genre'].unique())
        component_id = component_metadata['redundancy_component_id'].iloc[0]

        # Exclude an entire redundant component when its members
        # contain contradictory genre annotations.
        if len(component_genres) > 1:
            if not CURATION_CONFIG['exclude_conflicting_redundant_components']:
                raise ValueError( "A conflicting redundant component requires "
                    "an explicit annotation resolution strategy." )
            recording_curation_df.loc[members, 'retained_for_modeling'] = False
            recording_curation_df.loc[members, 'curation_status'] = "excluded_genre_conflict"
            recording_curation_df.loc[members, 'curation_reason'] = ( "Redundant audio component contains "
                "conflicting genre annotations" )
            recording_curation_df.loc[members, 'representative_recording_id'] = None
            curation_decisions.append({ "redundancy_component_id": component_id,
                "n_original_recordings": len(members), "genres": component_genres, "recording_ids": members,
                "representative_recording_id": None, "n_retained": 0, "n_excluded": len(members),
                "decision": "exclude_conflicting_component" })
            continue

        # Select a representative recording deterministically.
        #
        # First minimize the absolute duration adjustment required.
        # Then use the recording identifier to resolve ties.
        component_metadata['absolute_duration_difference'] = (component_metadata['duration'] - PREPROCESSING_CONFIG['recording_duration']).abs()
        component_metadata = ( component_metadata.reset_index(drop=True).sort_values(
                ['absolute_duration_difference', 'recording_id'], kind="mergesort" ) )
        representative_id = component_metadata['recording_id'].iloc[0]
        redundant_ids = [recording_id for recording_id in members if recording_id != representative_id]
        recording_curation_df.loc[members, 'representative_recording_id'] = representative_id
        recording_curation_df.loc[representative_id, 'curation_status'] = "retained_representative"
        recording_curation_df.loc[representative_id, 'curation_reason'] = (
            "Deterministically selected representative " "of redundant audio component" )
        recording_curation_df.loc[redundant_ids, 'retained_for_modeling'] = False
        recording_curation_df.loc[redundant_ids, 'curation_status'] = "excluded_redundancy"
        recording_curation_df.loc[redundant_ids, 'curation_reason'] = ( "Redundant audio content represented "
            "by another retained recording" )
        curation_decisions.append({ "redundancy_component_id": component_id,
            "n_original_recordings": len(members), "genres": component_genres, "recording_ids": members,
            "representative_recording_id": representative_id, "n_retained": 1, "n_excluded": len(redundant_ids),
            "decision": "retain_single_representative" })

    recording_curation_df = (
        recording_curation_df.reset_index(drop=True).sort_values('recording_id').reset_index(drop=True) )

    curation_decisions_df = pd.DataFrame(curation_decisions)

    curated_recordings_df = (
        recording_curation_df.loc[recording_curation_df['retained_for_modeling']].copy().reset_index(drop=True) )

    curation_excluded_recordings_df = (
        recording_curation_df.loc[~recording_curation_df['retained_for_modeling']].copy().reset_index(drop=True) )

    N_CURATED_RECORDINGS = len(curated_recordings_df)

    print("\n" + "=" * 65)
    print("DATASET CURATION SUMMARY")

    print(f'Original recordings: {len(recording_curation_df):,}')

    print(f'Integrity-eligible recordings: {len(eligible_ids):,}')

    print(f'Retained recordings: {N_CURATED_RECORDINGS:,}')

    print(f'Total excluded recordings: {len(curation_excluded_recordings_df):,}')

    print(f'Overall retention rate: {100 * N_CURATED_RECORDINGS / len(recording_curation_df):.2f}%')

    print("\nCURATION STATUS DISTRIBUTION")

    curation_status_summary_df = (
        recording_curation_df['curation_status'].value_counts().rename_axis('Curation status').reset_index(name="Recordings")
    )

    display(curation_status_summary_df)

    print("\nREDUNDANT COMPONENT CURATION DECISIONS")

    display(curation_decisions_df)

    print("\nEXCLUDED RECORDINGS")

    display( curation_excluded_recordings_df[ [ "recording_id", "genre", "curation_status", "curation_reason",
                "representative_recording_id", "acoustic_group_id" ] ] )

    # 2.5.7. CLASS DISTRIBUTION AND RETAINED ACOUSTIC GROUPS

    original_genre_counts = ( recording_curation_df['genre'].value_counts().sort_index() )

    integrity_genre_counts = (
        recording_curation_df.loc[recording_curation_df['integrity_eligible'], 'genre'].value_counts().sort_index()
    )

    curated_genre_counts = ( curated_recordings_df['genre'].value_counts().sort_index() )

    genre_curation_summary_df = pd.DataFrame({ "original_recordings": original_genre_counts,
        "integrity_eligible_recordings": integrity_genre_counts, "curated_recordings": curated_genre_counts
    }).fillna(0).astype(int)

    genre_curation_summary_df["integrity_exclusions"] = ( genre_curation_summary_df["original_recordings"]
        - genre_curation_summary_df["integrity_eligible_recordings"] )

    genre_curation_summary_df["curation_exclusions"] = (
        genre_curation_summary_df['integrity_eligible_recordings'] - genre_curation_summary_df['curated_recordings']
    )

    genre_curation_summary_df["total_exclusions"] = (
        genre_curation_summary_df['original_recordings'] - genre_curation_summary_df['curated_recordings'] )

    genre_curation_summary_df["curated_percentage"] = (
        100 * genre_curation_summary_df['curated_recordings'] / N_CURATED_RECORDINGS )

    genre_curation_summary_df["retention_rate"] = (
        100 * genre_curation_summary_df['curated_recordings'] / genre_curation_summary_df['original_recordings'] )

    print("\n" + "=" * 65)
    print("GENRE DISTRIBUTION AFTER DATASET CURATION")

    display(genre_curation_summary_df.round(4))

    print(f'Largest class: {curated_genre_counts.max()} recordings')

    print(f'Smallest class: {curated_genre_counts.min()} recordings')

    print(f'Maximum/minimum class ratio: {curated_genre_counts.max() / curated_genre_counts.min():.4f}')

    # Summarize the acoustic groups that remain after curation.

    acoustic_group_summary_df = ( curated_recordings_df.groupby('acoustic_group_id').agg(
            n_recordings=("recording_id", "size"), recording_ids=("recording_id", list), genres=( "genre",
                lambda values: sorted(set(values)) ) ) .reset_index() )

    acoustic_group_summary_df["n_genres"] = ( acoustic_group_summary_df["genres"].apply(len) )

    N_ACOUSTIC_GROUPS = len(acoustic_group_summary_df)

    multi_recording_groups_df = (
        acoustic_group_summary_df.loc[acoustic_group_summary_df['n_recordings'] > 1].copy().sort_values(
            ["n_recordings", "acoustic_group_id"], ascending=[False, True] ) .reset_index(drop=True) )

    print("\n" + "=" * 65)
    print("RETAINED ACOUSTIC GROUP SUMMARY")

    print(f'Retained recordings: {N_CURATED_RECORDINGS:,}')

    print(f'Retained acoustic groups: {N_ACOUSTIC_GROUPS:,}')

    print(f"Singleton acoustic groups: {sum(acoustic_group_summary_df['n_recordings'] == 1):,}")

    print(f'Multi-recording acoustic groups: {len(multi_recording_groups_df):,}')

    print(f"Largest retained acoustic group: {acoustic_group_summary_df['n_recordings'].max()} recordings")

    print("\nMULTI-RECORDING ACOUSTIC GROUPS")

    display(multi_recording_groups_df)

    # Visualize the class distribution before and after curation.

    fig, ax = plt.subplots(figsize=(13, 5))

    plot_positions = np.arange(len(genre_curation_summary_df))

    bar_width = 0.26

    ax.bar( plot_positions - bar_width, genre_curation_summary_df["original_recordings"], width=bar_width,
        label="Original dataset", color="steelblue" )

    ax.bar( plot_positions, genre_curation_summary_df["integrity_eligible_recordings"], width=bar_width,
        label="After integrity verification", color="darkorange" )

    ax.bar( plot_positions + bar_width, genre_curation_summary_df["curated_recordings"], width=bar_width,
        label="After dataset curation", color="seagreen" )

    ax.set_xticks(plot_positions)

    ax.set_xticklabels(genre_curation_summary_df.index, rotation=30, ha='right')

    ax.set_xlabel("Musical genre")
    ax.set_ylabel("Number of recordings")

    ax.set_title('Genre Distribution Before and After Dataset Curation')

    ax.legend()

    ax.grid(axis='y', alpha=0.25)

    plt.tight_layout()
    save_current_figure()

    # 2.5.8. STRATIFIED GROUPED PARTITIONING UTILITIES

    # Establish the recording order used throughout partitioning.

    partition_manifest_df = ( curated_recordings_df.copy().sort_values('recording_id').reset_index(drop=True) )

    GENRE_CLASSES = sorted(partition_manifest_df['genre'].unique())

    def create_grouped_folds( metadata_df, n_splits, random_seed ):
        """
        Assign each recording to exactly one stratified grouped fold.

        Fold identifiers are one-based for easier interpretation.
        """
        metadata_df = metadata_df.reset_index(drop=True)
        labels = metadata_df["genre"].to_numpy()
        groups = metadata_df['acoustic_group_id'].to_numpy()
        fold_assignments = np.full(len(metadata_df), -1, dtype=np.int32)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

        # No acoustic features are required to construct the folds.
        placeholder_features = np.zeros((len(metadata_df), 1), dtype=np.float32)
        for fold_id, (train_idx, fold_idx) in enumerate( splitter.split(placeholder_features, labels, groups),
            start=1 ):
            assert np.all(fold_assignments[fold_idx] == -1)
            fold_assignments[fold_idx] = fold_id
            assert not set(groups[train_idx]) & set(groups[fold_idx])
        assert np.all(fold_assignments >= 1)
        return fold_assignments

    def create_grouped_holdout( metadata_df, target_fraction, random_seed ):
        """
        Construct an approximately stratified grouped holdout.

        Candidate folds are generated using predefined grouped
        cross-validation configurations.

        Candidate selection depends exclusively on recording counts,
        class distributions and acoustic group membership.
        """
        metadata_df = metadata_df.reset_index(drop=True)
        labels = metadata_df["genre"].to_numpy()
        groups = metadata_df['acoustic_group_id'].to_numpy()
        classes = sorted(set(labels))
        n_recordings = len(metadata_df)
        total_class_counts = (
            pd.Series(labels).value_counts().reindex(classes, fill_value=0).to_numpy(dtype=np.float64) )
        expected_holdout_class_counts = ( total_class_counts * target_fraction )
        placeholder_features = np.zeros((n_recordings, 1), dtype=np.float32)
        best_candidate = None
        best_candidate_key = None
        for n_splits in CURATION_CONFIG['holdout_candidate_n_splits']:
            for seed_offset in range(CURATION_CONFIG['holdout_candidate_seeds']):
                candidate_seed = ( random_seed + seed_offset )
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=candidate_seed)
                for fold_id, ( remaining_idx, holdout_idx
                ) in enumerate(splitter.split(placeholder_features, labels, groups), start=1):
                    holdout_class_counts = (
                        pd.Series(labels[holdout_idx]).value_counts().reindex(classes, fill_value=0).to_numpy(dtype=np.float64)
                    )
                    remaining_class_counts = ( total_class_counts - holdout_class_counts )

                    # Require every class in both partitions.
                    if ( np.any(holdout_class_counts == 0) or np.any(remaining_class_counts == 0) ):
                        continue
                    actual_fraction = ( len(holdout_idx) / n_recordings )
                    size_error = abs(actual_fraction - target_fraction) / target_fraction
                    class_error = np.mean(
                        np.abs(holdout_class_counts - expected_holdout_class_counts) / expected_holdout_class_counts
                    )
                    objective_score = ( CURATION_CONFIG['holdout_size_error_weight'] * size_error +
                        CURATION_CONFIG['holdout_class_error_weight'] * class_error )

                    # Use deterministic tie-breaking criteria.
                    candidate_key = ( objective_score, size_error, class_error, n_splits, candidate_seed, fold_id
                    )
                    if ( best_candidate_key is None or candidate_key < best_candidate_key ):
                        best_candidate_key = candidate_key
                        best_candidate = { "remaining_indices": ( remaining_idx.copy() ), "holdout_indices": (
                                holdout_idx.copy() ), "target_fraction": target_fraction,
                            "actual_fraction": actual_fraction, "n_splits": n_splits,
                            "random_seed": candidate_seed, "selected_fold": fold_id,
                            "size_error": float(size_error), "class_error": float(class_error),
                            "objective_score": float(objective_score) }
        if best_candidate is None:
            raise RuntimeError('No valid stratified grouped holdout candidate was identified.')
        assert not set(groups[best_candidate['remaining_indices']]) & set(groups[best_candidate['holdout_indices']])
        return best_candidate

    def validate_partition( metadata_df, partition_column, expected_roles=("train", "validation", "test") ):
        """
        Validate recording-level and group-level independence
        for an experimental partition.
        """
        expected_classes = set(metadata_df['genre'])
        observed_roles = set(metadata_df[partition_column])
        checks = { "unique_recording_ids": ( metadata_df["recording_id"].is_unique ),
            "complete_partition_assignments": ( metadata_df[partition_column].notna().all() ),
            "expected_partition_roles": ( observed_roles == set(expected_roles) ) }
        recording_sets = {}
        group_sets = {}
        for role in expected_roles:
            role_df = metadata_df.loc[metadata_df[partition_column] == role]
            recording_sets[role] = set(role_df['recording_id'])
            group_sets[role] = set(role_df['acoustic_group_id'])
            checks[f"{role}_nonempty"] = ( len(role_df) > 0 )
            checks[f"{role}_all_genres_present"] = ( set(role_df["genre"]) == expected_classes )
        for role_a, role_b in combinations(expected_roles, 2):
            checks[f'{role_a}_{role_b}_recording_disjoint'] = not bool(recording_sets[role_a] & recording_sets[role_b])
            checks[f'{role_a}_{role_b}_group_disjoint'] = not bool(group_sets[role_a] & group_sets[role_b])
        checks["complete_recording_coverage"] = (
            set().union(*recording_sets.values()) == set(metadata_df['recording_id']) )
        return checks

    def summarize_partition( metadata_df, partition_column, protocol_name, iteration ):
        """
        Summarize recording counts, group counts and class
        proportions for an experimental partition.
        """
        summary_rows = []
        for role in ["train", "validation", "test"]:
            role_df = metadata_df.loc[metadata_df[partition_column] == role]
            class_counts = ( role_df['genre'].value_counts().reindex(GENRE_CLASSES, fill_value=0) )
            summary_row = { "protocol": protocol_name, "iteration": iteration, "partition": role,
                "recordings": len(role_df), "acoustic_groups": ( role_df["acoustic_group_id"].nunique() ),
                "percentage": ( 100 * len(role_df) / len(metadata_df) ), "expected_segments": (
                    len(role_df) * SEGMENTS_PER_RECORDING ) }
            for genre in GENRE_CLASSES:
                summary_row[genre] = int(class_counts[genre])
            summary_rows.append(summary_row)
        return summary_rows

    # 2.5.9. PROTOCOL A — STRATIFIED GROUPED FIVE-FOLD CV

    partition_manifest_df["protocol_a_fold"] = ( create_grouped_folds( metadata_df=partition_manifest_df,
            n_splits=EVALUATION_CONFIG["protocol_a"]["n_splits"], random_seed=RANDOM_SEED ) )

    protocol_a_summary_rows = []
    protocol_a_validation_rows = []

    protocol_a_n_splits = EVALUATION_CONFIG['protocol_a']['n_splits']

    for iteration in range(1, protocol_a_n_splits + 1):
        test_fold = iteration
        validation_fold = iteration % protocol_a_n_splits + 1
        partition_column = ( f"protocol_a_run_{iteration}" )
        partition_manifest_df[partition_column] = ( np.select( [
                    partition_manifest_df['protocol_a_fold'] == test_fold,
                    partition_manifest_df['protocol_a_fold'] == validation_fold ], ['test', 'validation'],
                default="train" ) )
        partition_checks = validate_partition(partition_manifest_df, partition_column)
        protocol_a_validation_rows.append({ "iteration": iteration,
            "checks_passed": sum(partition_checks.values()), "total_checks": len(partition_checks),
            "all_checks_passed": all(partition_checks.values()) })
        protocol_a_summary_rows.extend(
            summarize_partition(partition_manifest_df, partition_column, 'Protocol A', iteration) )

    protocol_a_summary_df = pd.DataFrame(protocol_a_summary_rows)

    protocol_a_validation_df = pd.DataFrame(protocol_a_validation_rows)

    protocol_a_fold_distribution_df = pd.crosstab( partition_manifest_df["genre"],
        partition_manifest_df["protocol_a_fold"], margins=True, margins_name="Total" )

    print("\n" + "=" * 65)
    print("PROTOCOL A — STRATIFIED GROUPED FIVE-FOLD CV")

    print("\nGENRE DISTRIBUTION ACROSS FIXED FOLDS")

    display(protocol_a_fold_distribution_df)

    print("\nEXPERIMENTAL PARTITION SUMMARY")

    display( protocol_a_summary_df[
            ['iteration', 'partition', 'recordings', 'acoustic_groups', 'percentage', 'expected_segments']
        ].round(4) )

    print("\nPARTITION VALIDATION")

    display(protocol_a_validation_df)

    # 2.5.10. PROTOCOL B — FIVE-FOLD CV + INDEPENDENT TEST

    # Construct the independent test partition before creating
    # the development cross-validation folds.

    protocol_b_holdout = create_grouped_holdout( metadata_df=partition_manifest_df,
        target_fraction=EVALUATION_CONFIG['protocol_b']['independent_test_fraction'], random_seed=RANDOM_SEED )

    protocol_b_development_indices = ( protocol_b_holdout["remaining_indices"] )

    protocol_b_test_indices = ( protocol_b_holdout["holdout_indices"] )

    partition_manifest_df["protocol_b_partition"] = ( "development" )

    partition_manifest_df.loc[protocol_b_test_indices, 'protocol_b_partition'] = "test"

    protocol_b_development_df = (
        partition_manifest_df.iloc[protocol_b_development_indices].copy().reset_index(drop=True) )

    development_fold_assignments = create_grouped_folds( metadata_df=protocol_b_development_df,
        n_splits=EVALUATION_CONFIG['protocol_b']['n_splits'], random_seed=RANDOM_SEED )

    # Fold zero is reserved exclusively for the independent
    # test partition.

    partition_manifest_df['protocol_b_development_fold'] = 0

    partition_manifest_df.loc[protocol_b_development_indices, 'protocol_b_development_fold'] = development_fold_assignments

    protocol_b_summary_rows = []
    protocol_b_validation_rows = []

    protocol_b_n_splits = EVALUATION_CONFIG['protocol_b']['n_splits']

    for iteration in range(1, protocol_b_n_splits + 1):
        partition_column = ( f"protocol_b_run_{iteration}" )
        partition_manifest_df[partition_column] = ( np.select( [
                    partition_manifest_df['protocol_b_partition'] == 'test',
                    partition_manifest_df['protocol_b_development_fold'] == iteration ], ['test', 'validation'],
                default="train" ) )
        partition_checks = validate_partition(partition_manifest_df, partition_column)
        protocol_b_validation_rows.append({ "iteration": iteration,
            "checks_passed": sum(partition_checks.values()), "total_checks": len(partition_checks),
            "all_checks_passed": all(partition_checks.values()) })
        protocol_b_summary_rows.extend(
            summarize_partition(partition_manifest_df, partition_column, 'Protocol B', iteration) )

    protocol_b_summary_df = pd.DataFrame(protocol_b_summary_rows)

    protocol_b_validation_df = pd.DataFrame(protocol_b_validation_rows)

    protocol_b_fold_distribution_df = pd.crosstab( partition_manifest_df["genre"],
        partition_manifest_df["protocol_b_development_fold"], margins=True, margins_name="Total" )

    protocol_b_fold_distribution_df = ( protocol_b_fold_distribution_df.rename(columns={0: 'Independent test'}) )

    print("\n" + "=" * 65)
    print("PROTOCOL B — FIVE-FOLD CV + INDEPENDENT TEST")

    print(f'Development recordings: {len(protocol_b_development_indices):,}')

    print(f'Independent test recordings: {len(protocol_b_test_indices):,}')

    print(f"Actual independent test proportion: {100 * protocol_b_holdout['actual_fraction']:.4f}%")

    print("\nINDEPENDENT TEST SELECTION CONFIGURATION")

    display( pd.DataFrame( [ (key, value) for key, value in protocol_b_holdout.items()
                if key not in {'remaining_indices', 'holdout_indices'} ], columns=["Parameter", "Value"] ) )

    print("\nGENRE DISTRIBUTION ACROSS DEVELOPMENT FOLDS")

    display(protocol_b_fold_distribution_df)

    print("\nEXPERIMENTAL PARTITION SUMMARY")

    display( protocol_b_summary_df[
            ['iteration', 'partition', 'recordings', 'acoustic_groups', 'percentage', 'expected_segments']
        ].round(4) )

    print("\nPARTITION VALIDATION")

    display(protocol_b_validation_df)

    # 2.5.11. FALLBACK — STRATIFIED GROUPED HOLDOUT

    # Reuse the independent test partition from Protocol B.
    #
    # This avoids creating a different test dataset for the fallback
    # protocol and improves consistency between these alternatives.

    fallback_test_indices = ( protocol_b_test_indices.copy() )

    fallback_remaining_indices = ( protocol_b_development_indices.copy() )

    fallback_development_df = (
        partition_manifest_df.iloc[fallback_remaining_indices].copy().reset_index(drop=True) )

    # Calculate the required validation fraction relative to
    # the remaining development dataset.

    fallback_validation_fraction = (
        EVALUATION_CONFIG['fallback_protocol']['validation_fraction'] * len(partition_manifest_df)
        / len(fallback_development_df) )

    fallback_validation_holdout = create_grouped_holdout( metadata_df=fallback_development_df,
        target_fraction=fallback_validation_fraction, random_seed=RANDOM_SEED + 100 )

    # Convert development-local indices back to the original
    # recording manifest indices.

    fallback_train_indices = fallback_remaining_indices[fallback_validation_holdout['remaining_indices']]

    fallback_validation_indices = fallback_remaining_indices[fallback_validation_holdout['holdout_indices']]

    partition_manifest_df["fallback_partition"] = None

    partition_manifest_df.loc[fallback_train_indices, 'fallback_partition'] = "train"

    partition_manifest_df.loc[fallback_validation_indices, 'fallback_partition'] = "validation"

    partition_manifest_df.loc[fallback_test_indices, 'fallback_partition'] = "test"

    fallback_partition_checks = validate_partition(partition_manifest_df, 'fallback_partition')

    fallback_summary_df = pd.DataFrame(
        summarize_partition(partition_manifest_df, 'fallback_partition', 'Fallback', 1) )

    fallback_genre_distribution_df = pd.crosstab( partition_manifest_df["genre"],
        partition_manifest_df["fallback_partition"], margins=True, margins_name="Total" )

    fallback_genre_distribution_df = (
        fallback_genre_distribution_df.reindex(columns=['train', 'validation', 'test', 'Total']) )

    print("\n" + "=" * 65)
    print("FALLBACK — STRATIFIED GROUPED HOLDOUT")

    print("\nGENRE DISTRIBUTION")

    display(fallback_genre_distribution_df)

    print("\nEXPERIMENTAL PARTITION SUMMARY")

    display(
        fallback_summary_df[['partition', 'recordings', 'acoustic_groups', 'percentage', 'expected_segments']].round(4)
    )

    print("\nPARTITION VALIDATION")

    display(pd.DataFrame(fallback_partition_checks.items(), columns=['Validation check', 'Passed']))

    # 2.5.12. CONSOLIDATED VALIDATION AND PARTITION SUMMARY

    protocol_a_run_columns = [f'protocol_a_run_{iteration}' for iteration in range(1, protocol_a_n_splits + 1)]

    protocol_b_run_columns = [f'protocol_b_run_{iteration}' for iteration in range(1, protocol_b_n_splits + 1)]

    all_partition_columns = ( protocol_a_run_columns + protocol_b_run_columns + ['fallback_partition'] )

    protocol_a_roles = ( partition_manifest_df[protocol_a_run_columns] )

    protocol_b_roles = ( partition_manifest_df[protocol_b_run_columns] )

    protocol_b_test_mask = ( partition_manifest_df['protocol_b_partition'] == 'test' )

    protocol_b_development_mask = ( ~protocol_b_test_mask )

    retained_ids = set(partition_manifest_df['recording_id'])

    excluded_ids = set(curation_excluded_recordings_df['recording_id'])

    # Check the number of retained recordings within every
    # redundant component.

    redundant_component_retained_counts = ( partition_manifest_df.groupby('redundancy_component_id').size() )

    # Identify a common training-only subset for computational
    # benchmarking.
    #
    # The benchmark corresponds to the first experimental
    # iteration of each candidate protocol.

    benchmark_mask = ( ( partition_manifest_df['protocol_a_run_1'] == 'train' ) & (
            partition_manifest_df['protocol_b_run_1'] == 'train' ) & (
            partition_manifest_df['fallback_partition'] == 'train' ) )

    benchmark_recordings_df = ( partition_manifest_df.loc[benchmark_mask].copy().reset_index(drop=True) )

    partition_manifest_df["benchmark_eligible"] = ( benchmark_mask )

    # The complete curation inventory preserves excluded recordings.
    # Partition assignments are available only for retained recordings.

    partition_metadata_columns = [ "recording_id", "protocol_a_fold", "protocol_b_partition",
        "protocol_b_development_fold", "benchmark_eligible" ] + all_partition_columns

    complete_recording_manifest_df = ( recording_curation_df.merge(
            partition_manifest_df[partition_metadata_columns], on="recording_id", how="left",
            validate="one_to_one" ) )

    # Verify that all documented grouping relationships remain
    # represented by the same acoustic group.

    active_grouping_relationships_df = ( grouping_relationships_df.loc[
            grouping_relationships_df['relationship_type'].isin(grouping_relationship_types) ] )

    all_relationships_grouped = all(
        acoustic_group_mapping[row.recording_id_a] == acoustic_group_mapping[row.recording_id_b]
        for row in active_grouping_relationships_df.itertuples(index=False) )

    # Verify representative selection and conflict exclusions
    # independently for every redundant component.

    representative_selection_valid = True
    conflicting_components_excluded = True

    for members in redundancy_components:
        component_df = recording_curation_df.loc[recording_curation_df['recording_id'].isin(members)]
        retained_component_df = component_df.loc[component_df['retained_for_modeling']]
        if component_df["genre"].nunique() > 1:
            if len(retained_component_df) != 0:
                conflicting_components_excluded = False
        else:
            expected_representative = ( component_df.assign(
                    duration_error=(component_df['duration'] - PREPROCESSING_CONFIG['recording_duration']).abs() )
                .sort_values( ["duration_error", "recording_id"] ) ["recording_id"] .iloc[0] )
            if ( len(retained_component_df) != 1
                or retained_component_df['recording_id'].iloc[0] != expected_representative ):
                representative_selection_valid = False

    # Confirm that each acoustic group has a single fold assignment.

    protocol_a_group_fold_counts = (
        partition_manifest_df.groupby('acoustic_group_id')['protocol_a_fold'].nunique() )

    protocol_b_group_fold_counts = (
        partition_manifest_df.groupby('acoustic_group_id')['protocol_b_development_fold'].nunique() )

    curation_partition_checks = { "Complete original recording inventory": (
            len(complete_recording_manifest_df) == len(recording_inventory_df) ),
        "Unique original recording identifiers": ( complete_recording_manifest_df['recording_id'].is_unique ),
        "Unique curated recording identifiers": ( partition_manifest_df['recording_id'].is_unique ),
        "Retained and excluded recordings are disjoint": ( not bool(retained_ids & excluded_ids) ),
        "Retained and excluded counts are consistent": (
            len(retained_ids) + len(excluded_ids) == len(recording_inventory_df) ),
        "All retained recordings passed integrity verification": ( retained_ids.issubset(eligible_ids) ),
        "Every excluded recording has a documented reason": (
            curation_excluded_recordings_df['curation_reason'].notna().all() ),
        "Every retained recording has an acoustic group": (
            partition_manifest_df['acoustic_group_id'].notna().all() ),
        "Every retained recording has a redundancy component": (
            partition_manifest_df['redundancy_component_id'].notna().all() ),
        "All expected musical genres remain represented": (
            len(GENRE_CLASSES) == PREPROCESSING_CONFIG['expected_num_classes'] ),
        "At most one representative per redundant component": ( redundant_component_retained_counts.le(1).all() ),
        "Representative selection follows deterministic criteria": ( representative_selection_valid ),
        "All conflicting redundant components are excluded": ( conflicting_components_excluded ),
        "All active acoustic relationships are grouped": ( all_relationships_grouped ),
        "Protocol A contains five nonempty folds": (
            partition_manifest_df['protocol_a_fold'].nunique() == protocol_a_n_splits ),
        "Protocol A acoustic groups occupy a single fold": ( protocol_a_group_fold_counts.eq(1).all() ),
        "Protocol A partitions pass all independence checks": (
            protocol_a_validation_df['all_checks_passed'].all() ), "Protocol A recordings tested exactly once": (
            protocol_a_roles.eq('test').sum(axis=1).eq(1).all() ),
        "Protocol A recordings validated exactly once": (
            protocol_a_roles.eq('validation').sum(axis=1).eq(1).all() ),
        "Protocol A recordings trained exactly three times": (
            protocol_a_roles.eq('train').sum(axis=1).eq(3).all() ),
        "Protocol B contains five nonempty development folds": (
            partition_manifest_df.loc[protocol_b_development_mask, 'protocol_b_development_fold'].nunique() == protocol_b_n_splits
        ), "Protocol B acoustic groups occupy a single fold": ( protocol_b_group_fold_counts.eq(1).all() ),
        "Protocol B partitions pass all independence checks": (
            protocol_b_validation_df['all_checks_passed'].all() ),
        "Protocol B independent test assignment is unchanged": (
            protocol_b_roles.loc[protocol_b_test_mask].eq('test').all().all() ),
        "Protocol B development recordings never enter test": (
            not protocol_b_roles.loc[protocol_b_development_mask].eq('test').any().any() ),
        "Protocol B development recordings validated once": (
            protocol_b_roles.loc[protocol_b_development_mask].eq('validation').sum(axis=1).eq(1).all() ),
        "Protocol B development recordings trained four times": (
            protocol_b_roles.loc[protocol_b_development_mask].eq('train').sum(axis=1).eq(4).all() ),
        "Fallback partition passes all independence checks": ( all(fallback_partition_checks.values()) ),
        "Fallback and Protocol B share the independent test": (
            partition_manifest_df['fallback_partition'].eq('test').equals(protocol_b_test_mask) ),
        "All retained recordings have complete assignments": (
            partition_manifest_df[all_partition_columns].notna().all().all() ),
        "Excluded recordings have no experimental assignments": ( complete_recording_manifest_df.loc[
                ~complete_recording_manifest_df['retained_for_modeling'], all_partition_columns
            ].isna().all().all() ), "Benchmark subset contains only common training data": ( benchmark_mask.any()
            and benchmark_recordings_df[['protocol_a_run_1', 'protocol_b_run_1', 'fallback_partition']].eq('train').all().all()
        ), "Benchmark subset contains every musical genre": (
            set(benchmark_recordings_df['genre']) == set(GENRE_CLASSES) ) }

    curation_partition_validation_df = pd.DataFrame( curation_partition_checks.items(),
        columns=["Validation check", "Passed"] )

    print("\n" + "=" * 65)
    print("CONSOLIDATED CURATION AND PARTITION VALIDATION")

    display(curation_partition_validation_df)

    n_passed_checks = int(curation_partition_validation_df['Passed'].sum())

    n_total_checks = len(curation_partition_validation_df)

    print(f'\nPassed checks: {n_passed_checks}/{n_total_checks}')

    failed_checks = (
        curation_partition_validation_df.loc[~curation_partition_validation_df['Passed'], 'Validation check'].tolist()
    )

    if failed_checks:
        raise RuntimeError('Curation or partition validation failed:\n' + '\n'.join(failed_checks))

    # Consolidate all experimental partition summaries.

    experimental_partition_summary_df = pd.concat(
        [protocol_a_summary_df, protocol_b_summary_df, fallback_summary_df], ignore_index=True )

    # Compare the mean partition sizes across the protocols.

    protocol_comparison_df = ( experimental_partition_summary_df.groupby(['protocol', 'partition']).agg(
            mean_recordings=("recordings", "mean"), minimum_recordings=("recordings", "min"),
            maximum_recordings=("recordings", "max"), mean_percentage=("percentage", "mean"),
            mean_expected_segments=("expected_segments", "mean") ) .reset_index() )

    print("\n" + "=" * 65)
    print("EXPERIMENTAL PROTOCOL COMPARISON")

    display(protocol_comparison_df.round(4))

    print("\n" + "=" * 65)
    print("TRAINING BENCHMARK SUBSET")

    print(f'Common training-only recordings: {len(benchmark_recordings_df):,}')

    print(f"Common training-only acoustic groups: {benchmark_recordings_df['acoustic_group_id'].nunique():,}")

    print(f'Expected benchmark segments: {len(benchmark_recordings_df) * SEGMENTS_PER_RECORDING:,}')

    display(
        benchmark_recordings_df['genre'].value_counts().sort_index().rename_axis('genre').reset_index(name="recordings")
    )

    # Visualize the class distribution across experimental folds.

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.heatmap( pd.crosstab(partition_manifest_df['genre'], partition_manifest_df['protocol_a_fold']),
        annot=True, fmt="d", cmap="Blues", linewidths=0.5, ax=ax, cbar_kws={"label": "Number of recordings"} )

    ax.set_title('Protocol A — Genre Distribution Across Grouped Folds')

    ax.set_xlabel("Fold")
    ax.set_ylabel("Musical genre")

    plt.tight_layout()
    save_current_figure()

    fig, ax = plt.subplots(figsize=(12, 6))

    protocol_b_heatmap_df = pd.crosstab( partition_manifest_df["genre"],
        partition_manifest_df["protocol_b_development_fold"] )

    protocol_b_heatmap_df = (
        protocol_b_heatmap_df.reindex(columns=[1, 2, 3, 4, 5, 0]).rename(columns={0: 'Independent test'}) )

    sns.heatmap( protocol_b_heatmap_df, annot=True, fmt="d", cmap="Greens", linewidths=0.5, ax=ax,
        cbar_kws={"label": "Number of recordings"} )

    ax.set_title('Protocol B — Development Folds and Independent Test')

    ax.set_xlabel("Experimental fold")
    ax.set_ylabel("Musical genre")

    plt.tight_layout()
    save_current_figure()

    # Visualize the average allocation of recordings across
    # the candidate evaluation protocols.

    protocol_percentage_df = (
        experimental_partition_summary_df.groupby(['protocol', 'partition'])['percentage'].mean().unstack().reindex(
            index=["Protocol A", "Protocol B", "Fallback"], columns=["train", "validation", "test"] ) )

    ax = protocol_percentage_df.plot( kind="barh", stacked=True, figsize=(12, 4),
        color=['steelblue', 'darkorange', 'seagreen'] )

    for container in ax.containers:
        ax.bar_label( container, labels=[f'{value:.2f}%' for value in container.datavalues], label_type="center",
            color="white", fontsize=10 )

    ax.set_xlim(0, 100)

    ax.set_xlabel('Percentage of curated recordings')

    ax.set_ylabel("Evaluation protocol")

    ax.set_title('Comparison of Experimental Partition Proportions')

    ax.legend(['Training', 'Validation', 'Testing'], loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3)

    ax.invert_yaxis()

    plt.tight_layout()
    save_current_figure()

    # FINAL CURATION AND PARTITIONING SUMMARY

    partitioning_elapsed_time = ( perf_counter() - partitioning_start_time )

    N_EXPECTED_SEGMENTS = ( N_CURATED_RECORDINGS * SEGMENTS_PER_RECORDING )

    expected_feature_memory_mib = (
        N_EXPECTED_SEGMENTS * np.prod(INPUT_SHAPE) * np.dtype(PREPROCESSING_CONFIG['dtype']).itemsize / 1024 ** 2
    )

    curation_partition_summary = { "original_recordings": int(len(recording_inventory_df)),
        "integrity_eligible_recordings": int(len(eligible_ids)),
        "integrity_exclusions": int((~recording_curation_df['integrity_eligible']).sum()),
        "redundancy_exclusions": int(recording_curation_df['curation_status'].eq('excluded_redundancy').sum()),
        "conflicting_genre_exclusions": int(
            recording_curation_df['curation_status'].eq('excluded_genre_conflict').sum() ),
        "total_excluded_recordings": int(len(curation_excluded_recordings_df)),
        "curated_recordings": int(N_CURATED_RECORDINGS), "retained_acoustic_groups": int(N_ACOUSTIC_GROUPS),
        "multi_recording_acoustic_groups": int(len(multi_recording_groups_df)),
        "documented_duplicate_relationships": int(len(duplicate_relationships_df)),
        "precautionary_grouping_relationships": int(len(precautionary_relationships_df)),
        "total_grouping_relationships": int(len(grouping_relationships_df)),
        "retained_genres": int(len(GENRE_CLASSES)), "segments_per_recording": int(SEGMENTS_PER_RECORDING),
        "expected_total_segments": int(N_EXPECTED_SEGMENTS),
        "expected_feature_memory_mib": round(float(expected_feature_memory_mib), 2),
        "benchmark_eligible_recordings": int(len(benchmark_recordings_df)),
        "validation_checks_passed": int(n_passed_checks), "validation_checks_total": int(n_total_checks),
        "execution_time_seconds": round(partitioning_elapsed_time, 2) }

    print("\n" + "=" * 65)
    print("FINAL CURATION AND PARTITIONING SUMMARY")

    display(pd.DataFrame(curation_partition_summary.items(), columns=['Metric', 'Value']))

    print("\nRECORDING PARTITION MANIFEST PREVIEW")

    display( partition_manifest_df[ [ "recording_id", "genre", "acoustic_group_id", "redundancy_component_id",
                "curation_status", "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
                "fallback_partition", "benchmark_eligible" ] ].head(15) )

    print("\nFinal evaluation protocol selection:")
    print("Pending computational training benchmark.")

    print("\nNo original audio files were modified or deleted.")

    print('\nRecording-level grouping and dataset partitioning completed successfully.')

    # ---- Source notebook code cell 14 ----
    print("\n[Preprocessing stage 14]", flush=True)
    # 2.6.1. CURATED RECORDING MANIFEST PREPARATION

    # Use the validated recording partition manifest generated in
    # Section 2.5 as the authoritative source for audio preprocessing.
    #
    # The complete recording manifest also contains excluded recordings
    # and is retained for dataset traceability and documentation.

    manifest_source_name = "partition_manifest_df"

    required_manifest_columns = [ "recording_id", "genre", "acoustic_group_id", "redundancy_component_id",
        "curation_status", "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
        "fallback_partition", "benchmark_eligible" ]

    # Verify that all required metadata columns are available.

    missing_manifest_columns = [ column for column in required_manifest_columns
        if column not in partition_manifest_df.columns ]

    if missing_manifest_columns:
        raise ValueError(f'Missing required recording manifest columns: {missing_manifest_columns}')

    # Select only recordings retained during dataset curation.

    retained_statuses = {'retained_unique', 'retained_representative'}

    preprocessing_recordings_df = (
        partition_manifest_df.loc[partition_manifest_df['curation_status'].isin(retained_statuses)].copy()
        .sort_values("recording_id") .reset_index(drop=True) )

    # Ensure that fold identifiers use consistent integer types.

    fold_columns = ['protocol_a_fold', 'protocol_b_development_fold']

    for column in fold_columns:
        fold_values = pd.to_numeric(preprocessing_recordings_df[column], errors='raise')
        if ( fold_values.isna().any() or not np.isfinite(fold_values).all() or (not (fold_values % 1 == 0).all())
        ):
            raise ValueError(f'Invalid fold identifiers detected in {column}.')
        preprocessing_recordings_df[column] = ( fold_values.astype("int64") )

    # The recording identifier corresponds to the relative audio path.

    if "relative_path" not in preprocessing_recordings_df.columns:
        preprocessing_recordings_df["relative_path"] = ( preprocessing_recordings_df["recording_id"] )

    # Validate the curated recording manifest before processing audio.

    manifest_checks = { "Nonempty curated recording manifest": ( len(preprocessing_recordings_df) > 0 ),
        "Unique recording identifiers": ( preprocessing_recordings_df["recording_id"].is_unique ),
        "Only retained recordings are included": (
            preprocessing_recordings_df['curation_status'].isin(retained_statuses).all() ),
        "All expected musical genres are represented": (
            preprocessing_recordings_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'] ),
        "Complete required metadata": ( preprocessing_recordings_df[required_manifest_columns].notna().all().all()
        ), "Valid Protocol A fold assignments": (
            preprocessing_recordings_df['protocol_a_fold'].isin(range(1, 6)).all() ),
        "Valid Protocol B partition assignments": (
            preprocessing_recordings_df['protocol_b_partition'].isin(['development', 'test']).all() ),
        "Valid Protocol B development fold assignments": ( preprocessing_recordings_df.loc[
                preprocessing_recordings_df['protocol_b_partition'] == 'development',
                "protocol_b_development_fold" ].isin(range(1, 6)).all() ),
        "Independent test recordings have no development fold": ( preprocessing_recordings_df.loc[
                preprocessing_recordings_df['protocol_b_partition'] == 'test', "protocol_b_development_fold"
            ].eq(0).all() ), "Valid fallback partition assignments": (
            preprocessing_recordings_df['fallback_partition'].isin(['train', 'validation', 'test']).all() ),
        "All retained audio files exist": (
            preprocessing_recordings_df['relative_path'].map(lambda path: (AUDIO_DIR / path).is_file()).all() ) }

    manifest_validation_df = pd.DataFrame({ "Validation check": list(manifest_checks.keys()),
        "Passed": list(manifest_checks.values()) })

    print("CURATED RECORDING MANIFEST PREPARATION")

    print(f"Manifest source: {manifest_source_name}")

    print(f'Recordings available for preprocessing: {len(preprocessing_recordings_df):,}')

    print(f"Musical genres: {preprocessing_recordings_df['genre'].nunique()}")

    print(f"Acoustic groups: {preprocessing_recordings_df['acoustic_group_id'].nunique():,}")

    print(f'Expected audio segments: {len(preprocessing_recordings_df) * SEGMENTS_PER_RECORDING:,}')

    print("\nRECORDING MANIFEST VALIDATION")

    display(manifest_validation_df)

    failed_manifest_checks = [check for check, passed in manifest_checks.items() if not passed]

    if failed_manifest_checks:
        raise RuntimeError(f'Recording manifest validation failed: {failed_manifest_checks}')

    print(f'\nPassed checks: {sum(manifest_checks.values())}/{len(manifest_checks)}')

    print("\nCURATED RECORDING MANIFEST PREVIEW")

    display(preprocessing_recordings_df[required_manifest_columns].head(10))

    print("\nCurated recording manifest prepared successfully.")

    # ---- Source notebook code cell 15 ----
    print("\n[Preprocessing stage 15]", flush=True)
    from functools import partial
    from src.audio_processing import load_original_audio, standardize_audio as standardize_audio_with_config
    standardize_audio = partial(standardize_audio_with_config, config=PREPROCESSING_CONFIG)

    # 2.6. AUDIO PREPROCESSING

    from numpy.lib.format import open_memmap
    import shutil

    import gc
    import os


    def release_stale_audio_mappings(paths):
        """Discard notebook array bindings to obsolete waveform files."""
        targets = {os.path.normcase(os.path.abspath(os.fspath(p))) for p in paths}

        def references_target(value):
            while isinstance(value, np.ndarray):
                if isinstance(value, np.memmap):
                    filename = getattr(value, "filename", None)
                    if filename is not None and os.path.normcase(os.path.abspath(os.fspath(filename))) in targets:
                        return True
                value = value.base
            return False

        namespace = globals()
        for name in list(namespace):
            if references_target(namespace.get(name)):
                namespace.pop(name, None)
        # IPython may retain arrays displayed as cell outputs.
        output_cache = namespace.get("Out")
        if isinstance(output_cache, dict):
            for key in list(output_cache):
                if references_target(output_cache.get(key)):
                    output_cache.pop(key, None)
        gc.collect()


    preprocessing_start_time = perf_counter()

    print("AUDIO PREPROCESSING")

    # 2.6.2. AUDIO PREPROCESSING CONFIGURATION

    # Retrieve the preprocessing parameters defined in Section 2.2.

    target_sample_rate = PREPROCESSING_CONFIG["sample_rate"]
    target_recording_duration = PREPROCESSING_CONFIG["recording_duration"]
    target_recording_samples = RECORDING_SAMPLES

    audio_dtype = np.dtype(PREPROCESSING_CONFIG["dtype"])

    n_recordings = len(preprocessing_recordings_df)

    # Define the output paths for the standardized waveforms
    # and their corresponding preprocessing metadata.

    PREPROCESSED_AUDIO_PATH = ( PROCESSED_DIR / "preprocessed_audio.npy" )

    AUDIO_PREPROCESSING_METADATA_PATH = ( PROCESSED_DIR / "audio_preprocessing_metadata.csv" )

    TEMP_AUDIO_PATH = ( PROCESSED_DIR / "preprocessed_audio.tmp.npy" )

    # Calculate the expected dimensions and storage requirements.

    preprocessed_audio_shape = ( n_recordings, target_recording_samples )

    expected_audio_bytes = ( n_recordings * target_recording_samples * audio_dtype.itemsize )

    expected_audio_mib = expected_audio_bytes / (1024 ** 2)
    expected_audio_gib = expected_audio_bytes / (1024 ** 3)

    available_disk_bytes = shutil.disk_usage(PROCESSED_DIR).free
    available_disk_gib = available_disk_bytes / (1024 ** 3)

    # Include a small additional storage margin.

    if available_disk_bytes < expected_audio_bytes * 1.10:
        raise RuntimeError('Insufficient disk space for standardized audio storage.')

    audio_preprocessing_config = { "target_sample_rate": target_sample_rate, "target_channels": 1,
        "target_duration_seconds": target_recording_duration, "target_samples": target_recording_samples,
        "recording_duration_handling": ( PREPROCESSING_CONFIG["recording_duration_handling"] ),
        "waveform_normalization": ( PREPROCESSING_CONFIG["waveform_normalization"] ),
        "resample_type": PREPROCESSING_CONFIG["resample_type"], "dtype": str(audio_dtype),
        "number_of_recordings": n_recordings, "expected_audio_shape": preprocessed_audio_shape,
        "expected_storage_mib": round(expected_audio_mib, 2),
        "expected_storage_gib": round(expected_audio_gib, 2), "available_disk_gib": round(available_disk_gib, 2),
        "storage_method": "NumPy memory-mapped array" }

    print("\nAUDIO PREPROCESSING CONFIGURATION")

    display(pd.DataFrame(audio_preprocessing_config.items(), columns=['Parameter', 'Value']))

    # The complete standardized audio collection is stored on disk
    # using a memory-mapped NumPy array.
    #
    # This avoids allocating the entire waveform collection as a
    # conventional in-memory array.
    #
    # Individual recordings can subsequently be accessed by row index
    # during audio segmentation and Log-Mel spectrogram extraction.

    # 2.6.3. AUDIO LOADING AND STANDARDIZATION FUNCTIONS

    # 2.6.4. SYNTHETIC PREPROCESSING VALIDATION

    # Validate the preprocessing functions using controlled synthetic
    # signals before applying them to the complete curated dataset.
    #
    # These tests verify the expected behavior independently of
    # the characteristics of the provided audio recordings.

    print("\n" + "=" * 65)
    print("SYNTHETIC PREPROCESSING VALIDATION")

    synthetic_time = ( np.arange(target_recording_samples) / target_sample_rate )

    synthetic_waveform = (0.25 * np.sin(2 * np.pi * 440 * synthetic_time)).astype(np.float32)

    # Test 1: A recording already matching the target configuration.

    unchanged_input = synthetic_waveform[:, np.newaxis]

    unchanged_output, unchanged_metadata = standardize_audio(unchanged_input, target_sample_rate)

    # Test 2: A recording longer than the target duration.

    long_input = np.concatenate([synthetic_waveform, synthetic_waveform[:1000]])[:, np.newaxis]

    long_output, long_metadata = standardize_audio(long_input, target_sample_rate)

    # Test 3: A recording shorter than the target duration.

    short_input = ( synthetic_waveform[:-1000, np.newaxis] )

    short_output, short_metadata = standardize_audio(short_input, target_sample_rate)

    # Test 4: A stereo recording requiring mono conversion.

    stereo_input = np.column_stack([synthetic_waveform, synthetic_waveform * 0.5])

    mono_output, mono_metadata = standardize_audio(stereo_input, target_sample_rate)

    # Test 5: A recording requiring resampling.

    synthetic_source_sample_rate = 16000

    resampling_time = (
        np.arange(int(synthetic_source_sample_rate * target_recording_duration)) / synthetic_source_sample_rate )

    resampling_input = (0.25 * np.sin(2 * np.pi * 440 * resampling_time)).astype(np.float32)[:, np.newaxis]

    resampled_output, resampled_metadata = standardize_audio(resampling_input, synthetic_source_sample_rate)

    # Test 6: A completely silent waveform must be rejected.

    silent_waveform_rejected = False

    try:
        standardize_audio(np.zeros((target_recording_samples, 1), dtype=np.float32), target_sample_rate)

    except ValueError:
        silent_waveform_rejected = True

    # Test 7: A waveform containing non-finite values must be rejected.

    nonfinite_input = unchanged_input.copy()
    nonfinite_input[100, 0] = np.nan

    nonfinite_waveform_rejected = False

    try:
        standardize_audio(nonfinite_input, target_sample_rate)

    except ValueError:
        nonfinite_waveform_rejected = True

    # Consolidate the synthetic validation checks.

    synthetic_preprocessing_checks = { "Unchanged recording preservation": (
            np.array_equal(unchanged_output, synthetic_waveform)
            and unchanged_metadata['duration_adjustment'] == 'unchanged' ), "Correct recording truncation": (
            len(long_output) == target_recording_samples and long_metadata["trimmed_samples"] == 1000
            and np.array_equal(long_output, synthetic_waveform) ), "Correct recording zero-padding": (
            len(short_output) == target_recording_samples and short_metadata["padded_samples"] == 1000
            and np.all(short_output[-1000:] == 0)
            and np.array_equal(short_output[:-1000], synthetic_waveform[:-1000]) ),
        "Correct stereo-to-mono conversion": ( mono_metadata["mono_conversion_applied"] and mono_output.ndim == 1
            and np.allclose(mono_output, synthetic_waveform * 0.75) ), "Correct sampling rate conversion": (
            resampled_metadata["resampling_applied"]
            and resampled_metadata['processed_sample_rate'] == target_sample_rate
            and len(resampled_output) == target_recording_samples and np.isfinite(resampled_output).all() ),
        "Waveform amplitude preservation": ( np.array_equal(unchanged_output, synthetic_waveform)
            and not unchanged_metadata['waveform_normalization_applied'] ), "Correct numerical precision": (
            unchanged_output.dtype == audio_dtype and long_output.dtype == audio_dtype
            and short_output.dtype == audio_dtype and mono_output.dtype == audio_dtype
            and resampled_output.dtype == audio_dtype ), "Silent waveform rejection": ( silent_waveform_rejected
        ), "Non-finite waveform rejection": ( nonfinite_waveform_rejected ) }

    synthetic_preprocessing_validation_df = pd.DataFrame({
        "Validation check": list(synthetic_preprocessing_checks.keys()),
        "Passed": list(synthetic_preprocessing_checks.values()) })

    display(synthetic_preprocessing_validation_df)

    failed_synthetic_checks = [check for check, passed in synthetic_preprocessing_checks.items() if not passed]

    if failed_synthetic_checks:
        raise RuntimeError(f'Synthetic preprocessing validation failed: {failed_synthetic_checks}')

    print( f"\nPassed synthetic checks: " f"{sum(synthetic_preprocessing_checks.values())}/"
        f"{len(synthetic_preprocessing_checks)}" )

    # Release temporary synthetic arrays.

    del synthetic_time
    del synthetic_waveform
    del unchanged_input, unchanged_output
    del long_input, long_output
    del short_input, short_output
    del stereo_input, mono_output
    del resampling_time, resampling_input, resampled_output
    del nonfinite_input

    # 2.6.5. COMPLETE DATASET AUDIO PREPROCESSING

    print("\n" + "=" * 65)
    print("COMPLETE DATASET AUDIO PREPROCESSING")

    dataset_processing_start_time = perf_counter()

    # Create a temporary memory-mapped array.
    #
    # Each row represents one standardized audio recording.
    # Each column represents one waveform sample.
    #
    # The waveform row index will be stored in the corresponding
    # recording metadata to preserve traceability.

    release_stale_audio_mappings([TEMP_AUDIO_PATH, PREPROCESSED_AUDIO_PATH])
    if TEMP_AUDIO_PATH.exists():
        TEMP_AUDIO_PATH.unlink()

    preprocessed_audio = open_memmap(TEMP_AUDIO_PATH, mode='w+', dtype=audio_dtype, shape=preprocessed_audio_shape)

    audio_preprocessing_records = []
    audio_preprocessing_errors = []

    # Process the recordings sequentially to limit memory consumption.

    for waveform_index, recording in progress_bar( enumerate(preprocessing_recordings_df.to_dict('records')),
        total=n_recordings, desc="Standardizing audio recordings", unit="recording" ):
        recording_id = recording["recording_id"]
        audio_path = ( AUDIO_DIR / recording["relative_path"] )
        try:

            # Load the original audio recording.
            waveform, original_sample_rate = load_original_audio(audio_path)

            # Apply the selected preprocessing configuration.
            standardized_waveform, processing_metadata = ( standardize_audio(waveform, original_sample_rate) )

            # Store the standardized waveform at its assigned row.
            preprocessed_audio[waveform_index, :] = ( standardized_waveform )

            # Preserve the recording identifier, genre, acoustic group,
            # curation status and all experimental partition assignments.
            recording_metadata = { **recording, "waveform_index": waveform_index, **processing_metadata,
                "preprocessing_success": True }
            audio_preprocessing_records.append(recording_metadata)

            # Release the current waveform before loading the next one.
            del waveform
            del standardized_waveform
        except Exception as error:
            audio_preprocessing_errors.append({ "recording_id": recording_id, "genre": recording["genre"],
                "waveform_index": waveform_index, "error_type": type(error).__name__, "error_details": str(error)
            })

    # Flush all processed waveforms to disk.

    preprocessed_audio.flush()

    dataset_processing_seconds = ( perf_counter() - dataset_processing_start_time )

    audio_preprocessing_errors_df = pd.DataFrame(audio_preprocessing_errors)

    print("\nAUDIO PREPROCESSING EXECUTION SUMMARY")

    print(f"Expected recordings:      {n_recordings:,}")

    print(f'Successfully processed:   {len(audio_preprocessing_records):,}')

    print(f'Processing errors:        {len(audio_preprocessing_errors):,}')

    print(f'Execution time:           {dataset_processing_seconds:.2f} seconds')

    # Unexpected preprocessing errors must not silently change the
    # curated dataset or invalidate the fixed experimental partitions.

    if audio_preprocessing_errors:
        print("\nAUDIO PREPROCESSING ERRORS")
        display(audio_preprocessing_errors_df)
        preprocessed_audio._mmap.close()
        del preprocessed_audio
        TEMP_AUDIO_PATH.unlink(missing_ok=True)
        raise RuntimeError( "Audio preprocessing failed for one or more retained "
            "recordings. Investigate these errors before proceeding." )

    # Create the recording-level preprocessing metadata table.

    audio_preprocessing_df = (
        pd.DataFrame(audio_preprocessing_records).sort_values('waveform_index').reset_index(drop=True) )

    print("\nPREPROCESSED RECORDING METADATA PREVIEW")

    preview_columns = [ "waveform_index", "recording_id", "genre", "original_sample_rate", "original_channels",
        "original_n_samples", "original_duration_seconds", "duration_adjustment", "trimmed_samples",
        "padded_samples", "processed_n_samples", "processed_duration_seconds" ]

    display(audio_preprocessing_df[preview_columns].head(10))

    # 2.6.6. AUDIO PREPROCESSING ANALYSIS AND VALIDATION

    print("\n" + "=" * 65)
    print("AUDIO STANDARDIZATION SUMMARY")

    n_resampled = int(audio_preprocessing_df['resampling_applied'].sum())

    n_mono_converted = int(audio_preprocessing_df['mono_conversion_applied'].sum())

    n_truncated = int(audio_preprocessing_df['duration_adjustment'].eq('truncated').sum())

    n_zero_padded = int(audio_preprocessing_df['duration_adjustment'].eq('zero_padded').sum())

    n_unchanged = int(audio_preprocessing_df['duration_adjustment'].eq('unchanged').sum())

    total_trimmed_samples = int(audio_preprocessing_df['trimmed_samples'].sum())

    total_padded_samples = int(audio_preprocessing_df['padded_samples'].sum())

    total_trimmed_seconds = ( total_trimmed_samples / target_sample_rate )

    total_padded_seconds = ( total_padded_samples / target_sample_rate )

    # Calculate the proportion of original post-resampling audio
    # samples removed through duration standardization.

    total_samples_before_standardization = (
        audio_preprocessing_df['samples_before_duration_standardization'].sum() )

    overall_trimmed_percentage = ( 100 * total_trimmed_samples / total_samples_before_standardization )

    # Calculate the proportion of the final standardized audio
    # collection represented by artificial zero-padding.

    overall_padding_percentage = ( 100 * total_padded_samples / (n_recordings * target_recording_samples) )

    print(f"Processed recordings:           {n_recordings:,}")
    print(f"Recordings resampled:           {n_resampled:,}")
    print(f"Recordings converted to mono:   {n_mono_converted:,}")
    print(f"Recordings truncated:           {n_truncated:,}")
    print(f"Recordings zero-padded:         {n_zero_padded:,}")
    print(f"Unchanged recording durations:  {n_unchanged:,}")

    print(f"\nTotal trimmed samples:          {total_trimmed_samples:,}")
    print(f"Total padded samples:           {total_padded_samples:,}")
    print(f"Total trimmed duration:         {total_trimmed_seconds:.6f} s")
    print(f"Total padded duration:          {total_padded_seconds:.6f} s")

    print(f'Overall trimmed proportion:     {overall_trimmed_percentage:.6f}%')

    print(f'Overall padding proportion:     {overall_padding_percentage:.6f}%')

    # Duration adjustment distribution

    duration_adjustment_order = ['truncated', 'zero_padded', 'unchanged']

    duration_adjustment_df = ( audio_preprocessing_df['duration_adjustment'].value_counts().reindex(
            duration_adjustment_order, fill_value=0 ) .rename_axis("Duration adjustment")
        .reset_index(name="Recordings") )

    duration_adjustment_df["Percentage"] = ( 100 * duration_adjustment_df['Recordings'] / n_recordings )

    print("\nDURATION ADJUSTMENT DISTRIBUTION")

    display(duration_adjustment_df.round(6))

    # Truncation statistics

    truncated_recordings_df = audio_preprocessing_df.loc[
        audio_preprocessing_df['duration_adjustment'] == 'truncated' ].copy()

    print("\nTRUNCATION STATISTICS")

    if not truncated_recordings_df.empty:
        display(
            truncated_recordings_df[['trimmed_samples', 'trimmed_seconds', 'trimmed_percentage']].describe().round(6)
        )
        print("\nRECORDINGS WITH THE LARGEST TRUNCATION")
        display( truncated_recordings_df.nlargest(10, 'trimmed_samples')[[ "recording_id", "genre",
                "original_duration_seconds", "trimmed_samples", "trimmed_seconds", "trimmed_percentage"
            ]].round(6) )

    else:
        print("No recordings required truncation.")

    # Zero-padding statistics

    padded_recordings_df = audio_preprocessing_df.loc[
        audio_preprocessing_df['duration_adjustment'] == 'zero_padded' ].copy()

    print("\nZERO-PADDING STATISTICS")

    if not padded_recordings_df.empty:
        display(
            padded_recordings_df[['padded_samples', 'padded_seconds', 'padding_percentage']].describe().round(6) )
        print("\nRECORDINGS WITH THE LARGEST ZERO-PADDING")
        display( padded_recordings_df.nlargest(10, 'padded_samples')[[ "recording_id", "genre",
                "original_duration_seconds", "padded_samples", "padded_seconds", "padding_percentage" ]].round(6)
        )

    else:
        print("No recordings required zero-padding.")

    # Genre-level preprocessing analysis

    print("\n" + "=" * 65)
    print("GENRE-LEVEL AUDIO PREPROCESSING SUMMARY")

    genre_preprocessing_summary_df = ( audio_preprocessing_df.groupby('genre').agg(
            recordings=("recording_id", "count"), resampled_recordings=( "resampling_applied", "sum" ),
            mono_converted_recordings=( "mono_conversion_applied", "sum" ), truncated_recordings=(
                "duration_adjustment", lambda values: values.eq("truncated").sum() ), padded_recordings=(
                "duration_adjustment", lambda values: values.eq("zero_padded").sum() ), unchanged_recordings=(
                "duration_adjustment", lambda values: values.eq("unchanged").sum() ), mean_original_duration=(
                "original_duration_seconds", "mean" ), total_trimmed_seconds=( "trimmed_seconds", "sum" ),
            total_padded_seconds=( "padded_seconds", "sum" ), mean_processed_duration=(
                "processed_duration_seconds", "mean" ) ) )

    display(genre_preprocessing_summary_df.round(6))

    # Visualization 1: Duration standardization by musical genre

    genre_duration_adjustment_df = pd.crosstab( audio_preprocessing_df["genre"],
        audio_preprocessing_df["duration_adjustment"] ).reindex( columns=duration_adjustment_order, fill_value=0 )

    ax = genre_duration_adjustment_df.plot( kind="bar", stacked=True, figsize=(12, 6),
        color=["#4C72B0", "#DD8452", "#55A868"], edgecolor="white" )

    ax.set_title('Recording Duration Adjustments by Musical Genre', fontsize=14, fontweight='bold')

    ax.set_xlabel("Musical genre")
    ax.set_ylabel("Number of recordings")

    ax.legend(title='Duration adjustment', labels=['Truncated', 'Zero-padded', 'Unchanged'])

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    save_current_figure()

    # Visualization 2: Original and standardized recording durations

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(data=audio_preprocessing_df, x='original_duration_seconds', bins=40, ax=axes[0], color='#4C72B0')

    axes[0].axvline(target_recording_duration, color='red', linestyle='--', label='Target duration')

    axes[0].set_title("Original Recording Durations")
    axes[0].set_xlabel("Duration (seconds)")
    axes[0].set_ylabel("Number of recordings")
    axes[0].legend()

    axes[1].bar([target_recording_duration], [n_recordings], width=0.01, color='#55A868')

    axes[1].set_xlim(target_recording_duration - 0.1, target_recording_duration + 0.1)

    axes[1].set_title("Standardized Recording Durations")
    axes[1].set_xlabel("Duration (seconds)")
    axes[1].set_ylabel("Number of recordings")

    axes[1].annotate( f"{n_recordings:,} recordings", xy=(target_recording_duration, n_recordings), xytext=(0, 5),
        textcoords="offset points", ha="center" )

    fig.suptitle('Recording Duration Before and After Standardization', fontsize=14, fontweight='bold')

    plt.tight_layout()
    save_current_figure()

    # Visualization 3: Amount of audio removed or padded

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if not truncated_recordings_df.empty:
        sns.histplot(data=truncated_recordings_df, x='trimmed_seconds', bins=30, color='#4C72B0', ax=axes[0])

    else:
        axes[0].text(0.5, 0.5, 'No truncated recordings', transform=axes[0].transAxes, ha='center')

    axes[0].set_title("Truncated Audio Duration")
    axes[0].set_xlabel("Removed duration (seconds)")
    axes[0].set_ylabel("Number of recordings")

    if not padded_recordings_df.empty:
        sns.histplot(data=padded_recordings_df, x='padded_seconds', bins=20, color='#DD8452', ax=axes[1])

    else:
        axes[1].text(0.5, 0.5, 'No zero-padded recordings', transform=axes[1].transAxes, ha='center')

    axes[1].set_title("Zero-Padded Audio Duration")
    axes[1].set_xlabel("Added duration (seconds)")
    axes[1].set_ylabel("Number of recordings")

    fig.suptitle('Magnitude of Recording Duration Adjustments', fontsize=14, fontweight='bold')

    plt.tight_layout()
    save_current_figure()

    # Validate stored waveforms in small batches

    print("\n" + "=" * 65)
    print("STORED WAVEFORM INTEGRITY VALIDATION")

    # Validate the stored waveform array in small batches rather
    # than loading the complete array into memory.

    validation_batch_size = 16

    all_stored_waveforms_finite = True
    all_stored_waveforms_non_silent = True

    stored_waveforms_checked = 0

    for batch_start in progress_bar( range(0, n_recordings, validation_batch_size),
        desc="Validating stored waveforms", unit="batch" ):
        batch_end = min(batch_start + validation_batch_size, n_recordings)
        waveform_batch = preprocessed_audio[batch_start:batch_end]
        all_stored_waveforms_finite = ( all_stored_waveforms_finite and bool(np.isfinite(waveform_batch).all()) )
        all_stored_waveforms_non_silent = (
            all_stored_waveforms_non_silent and bool(np.any(waveform_batch != 0, axis=1).all()) )
        stored_waveforms_checked += len(waveform_batch)
        del waveform_batch

    print(f'Stored waveforms inspected: {stored_waveforms_checked:,}')

    # Verify preservation of recording metadata and partitions

    partition_preservation_columns = [ "recording_id", "genre", "acoustic_group_id", "redundancy_component_id",
        "curation_status", "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
        "fallback_partition", "benchmark_eligible" ]

    reference_metadata = (
        preprocessing_recordings_df[partition_preservation_columns].set_index('recording_id').sort_index() )

    processed_metadata = (
        audio_preprocessing_df[partition_preservation_columns].set_index('recording_id').sort_index() )

    # Compare actual metadata values rather than requiring identical
    # Pandas numerical data types.

    metadata_preserved = True
    metadata_comparison_records = []

    for column in reference_metadata.columns:
        reference_values = reference_metadata[column]
        processed_values = processed_metadata[column]
        values_match = ( reference_values.index.equals(processed_values.index)
            and bool(reference_values.eq(processed_values).all()) )
        metadata_comparison_records.append({'Metadata column': column, 'Preserved': values_match})
        metadata_preserved = ( metadata_preserved and values_match )

    metadata_preservation_df = pd.DataFrame(metadata_comparison_records)

    print("\nEXPERIMENTAL METADATA PRESERVATION")

    display(metadata_preservation_df)

    # Validate the duration adjustment arithmetic

    duration_arithmetic_valid = bool( ( audio_preprocessing_df['samples_before_duration_standardization']
            - audio_preprocessing_df["trimmed_samples"] + audio_preprocessing_df["padded_samples"]
        ).eq(target_recording_samples).all() )

    mutually_exclusive_adjustments = bool(
        ~(audio_preprocessing_df['trimmed_samples'].gt(0) & audio_preprocessing_df['padded_samples'].gt(0)).any()
    )

    duration_adjustment_labels_valid = bool( ( ( audio_preprocessing_df['duration_adjustment'].eq('truncated')
                == audio_preprocessing_df["trimmed_samples"].gt(0) ) & (
                audio_preprocessing_df['duration_adjustment'].eq('zero_padded')
                == audio_preprocessing_df["padded_samples"].gt(0) ) & (
                audio_preprocessing_df['duration_adjustment'].eq('unchanged') == (
                    audio_preprocessing_df['trimmed_samples'].eq(0) & audio_preprocessing_df['padded_samples'].eq(0)
                ) ) ).all() )

    # Consolidated audio preprocessing validation

    print("\n" + "=" * 65)
    print("CONSOLIDATED AUDIO PREPROCESSING VALIDATION")

    audio_preprocessing_checks = { "All curated recordings were processed": (
            len(audio_preprocessing_df) == n_recordings ), "No unexpected preprocessing errors": (
            len(audio_preprocessing_errors) == 0 ), "Unique recording identifiers": (
            audio_preprocessing_df["recording_id"].is_unique ), "Complete curated recording coverage": (
            set(audio_preprocessing_df['recording_id']) == set(preprocessing_recordings_df['recording_id']) ),
        "Unique waveform row indices": ( audio_preprocessing_df["waveform_index"].is_unique ),
        "Continuous waveform row indices": (
            np.array_equal(audio_preprocessing_df['waveform_index'].to_numpy(), np.arange(n_recordings)) ),
        "Correct stored waveform array dimensions": ( preprocessed_audio.shape == preprocessed_audio_shape ),
        "Correct stored waveform numerical precision": ( preprocessed_audio.dtype == audio_dtype ),
        "All recordings have the target sampling rate": (
            audio_preprocessing_df['processed_sample_rate'].eq(target_sample_rate).all() ),
        "All recordings are mono": ( audio_preprocessing_df['processed_channels'].eq(1).all() ),
        "All recordings have the target number of samples": (
            audio_preprocessing_df['processed_n_samples'].eq(target_recording_samples).all() ),
        "All recordings have the target duration": (
            np.allclose(audio_preprocessing_df['processed_duration_seconds'], target_recording_duration) ),
        "All recordings were successfully standardized": ( audio_preprocessing_df['preprocessing_success'].all()
        ), "All processed waveform metadata report finite samples": (
            audio_preprocessing_df['processed_finite_samples'].all() ),
        "No processed recording is entirely silent": ( not audio_preprocessing_df['processed_is_silent'].any() ),
        "All stored waveforms were inspected": ( stored_waveforms_checked == n_recordings ),
        "All stored waveform samples are finite": ( all_stored_waveforms_finite ),
        "All stored waveforms contain nonzero samples": ( all_stored_waveforms_non_silent ),
        "Nonnegative truncation sample counts": ( audio_preprocessing_df['trimmed_samples'].ge(0).all() ),
        "Nonnegative padding sample counts": ( audio_preprocessing_df['padded_samples'].ge(0).all() ),
        "Correct duration adjustment arithmetic": ( duration_arithmetic_valid ),
        "Truncation and padding are mutually exclusive": ( mutually_exclusive_adjustments ),
        "Duration adjustment labels are consistent": ( duration_adjustment_labels_valid ),
        "Duration adjustment counts are complete": ( n_truncated + n_zero_padded + n_unchanged == n_recordings ),
        "No waveform normalization was applied": (
            not audio_preprocessing_df['waveform_normalization_applied'].any() ),
        "All expected musical genres remain represented": (
            audio_preprocessing_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'] ),
        "Recording and experimental metadata are preserved": ( metadata_preserved ),
        "Expected segment count remains unchanged": ( len(audio_preprocessing_df) * SEGMENTS_PER_RECORDING
            == len(preprocessing_recordings_df) * SEGMENTS_PER_RECORDING ) }

    audio_preprocessing_validation_df = pd.DataFrame({
        "Validation check": list(audio_preprocessing_checks.keys()),
        "Passed": list(audio_preprocessing_checks.values()) })

    display(audio_preprocessing_validation_df)

    failed_audio_preprocessing_checks = [ check for check, passed in audio_preprocessing_checks.items()
        if not passed ]

    n_passed_audio_checks = int(sum(audio_preprocessing_checks.values()))

    n_total_audio_checks = len(audio_preprocessing_checks)

    print(f'\nPassed checks: {n_passed_audio_checks}/{n_total_audio_checks}')

    if failed_audio_preprocessing_checks:
        preprocessed_audio._mmap.close()
        del preprocessed_audio
        TEMP_AUDIO_PATH.unlink(missing_ok=True)
        raise RuntimeError(f'Audio preprocessing validation failed: {failed_audio_preprocessing_checks}')

    # Save the validated standardized audio collection

    # Release the writable memory-mapped array before renaming the
    # temporary file. This is particularly important on Windows.

    preprocessed_audio.flush()
    preprocessed_audio._mmap.close()
    del preprocessed_audio

    # Release obsolete mappings before publishing the validated waveform file.
    release_stale_audio_mappings([TEMP_AUDIO_PATH, PREPROCESSED_AUDIO_PATH])
    try:
        TEMP_AUDIO_PATH.replace(PREPROCESSED_AUDIO_PATH)
    except PermissionError as exc:
        raise PermissionError(
            "Cannot publish the validated waveform file. Close other kernels or "
            "processes using either waveform file, then rerun prepare_data.py. "
            "The validated temporary file has not been deleted."
        ) from exc

    # Save the preprocessing metadata for reproducibility and
    # subsequent recording-level traceability.

    audio_preprocessing_df.to_csv(AUDIO_PREPROCESSING_METADATA_PATH, index=False)

    # Reopen the validated waveform collection in read-only mode.
    #
    # Subsequent notebook sections can access individual recordings
    # without loading the complete waveform collection into RAM.

    preprocessed_audio = np.load(PREPROCESSED_AUDIO_PATH, mmap_mode='r', allow_pickle=False)

    actual_audio_storage_mib = ( PREPROCESSED_AUDIO_PATH.stat().st_size / 1024 ** 2 )

    actual_audio_storage_gib = ( PREPROCESSED_AUDIO_PATH.stat().st_size / 1024 ** 3 )

    total_preprocessing_seconds = ( perf_counter() - preprocessing_start_time )

    # Final preprocessing summary

    print("\n" + "=" * 65)
    print("FINAL AUDIO PREPROCESSING SUMMARY")

    audio_preprocessing_summary = { "curated_recordings": n_recordings, "successfully_processed_recordings": (
            len(audio_preprocessing_df) ), "processing_errors": ( len(audio_preprocessing_errors) ),
        "retained_genres": ( audio_preprocessing_df["genre"].nunique() ), "retained_acoustic_groups": (
            audio_preprocessing_df['acoustic_group_id'].nunique() ), "recordings_resampled": n_resampled,
        "recordings_converted_to_mono": n_mono_converted, "recordings_truncated": n_truncated,
        "recordings_zero_padded": n_zero_padded, "recordings_with_unchanged_duration": n_unchanged,
        "total_trimmed_samples": total_trimmed_samples, "total_padded_samples": total_padded_samples,
        "total_trimmed_seconds": total_trimmed_seconds, "total_padded_seconds": total_padded_seconds,
        "overall_trimmed_percentage": ( overall_trimmed_percentage ), "overall_padding_percentage": (
            overall_padding_percentage ), "target_sample_rate": target_sample_rate, "target_channels": 1,
        "target_recording_duration": ( target_recording_duration ), "samples_per_recording": (
            target_recording_samples ), "expected_segments_per_recording": ( SEGMENTS_PER_RECORDING ),
        "expected_total_segments": ( n_recordings * SEGMENTS_PER_RECORDING ), "waveform_array_shape": (
            str(preprocessed_audio.shape) ), "waveform_dtype": ( str(preprocessed_audio.dtype) ),
        "waveform_storage_mib": ( actual_audio_storage_mib ), "waveform_storage_gib": ( actual_audio_storage_gib
        ), "waveform_normalization_applied": False, "experimental_metadata_preserved": ( metadata_preserved ),
        "synthetic_checks_passed": ( sum(synthetic_preprocessing_checks.values()) ), "synthetic_checks_total": (
            len(synthetic_preprocessing_checks) ), "validation_checks_passed": ( n_passed_audio_checks ),
        "validation_checks_total": ( n_total_audio_checks ), "dataset_processing_seconds": (
            dataset_processing_seconds ), "total_execution_seconds": ( total_preprocessing_seconds ) }

    audio_preprocessing_summary_df = pd.DataFrame(audio_preprocessing_summary.items(), columns=['Metric', 'Value'])

    display(audio_preprocessing_summary_df)

    print("\nOUTPUT FILES")

    print(f'Standardized audio: {PREPROCESSED_AUDIO_PATH}')

    print(f'Preprocessing metadata: {AUDIO_PREPROCESSING_METADATA_PATH}')

    print(f'\nStored waveform shape: {preprocessed_audio.shape}')

    print(f'Stored waveform dtype: {preprocessed_audio.dtype}')

    print(f'Waveform storage size: {actual_audio_storage_gib:.3f} GiB')

    print(f'Total execution time: {total_preprocessing_seconds:.2f} seconds')

    print("\nNo original audio files were modified or deleted.")

    print("No experimental partition assignments were modified.")

    print("Audio preprocessing completed successfully.")

    # ---- Source notebook code cell 18 ----
    print("\n[Preprocessing stage 18]", flush=True)
    from src.segmentation import (create_segmented_waveform_view, calculate_segment_boundaries, calculate_recording_padding_in_segment)

    # 2.7.1. AUDIO SEGMENTATION CONFIGURATION AND INPUT LOADING

    segmentation_start_time = perf_counter()

    print("AUDIO SEGMENTATION")

    # Define the input and output file paths.
    PREPROCESSED_AUDIO_PATH = ( PROCESSED_DIR / "preprocessed_audio.npy" )

    AUDIO_PREPROCESSING_METADATA_PATH = ( PROCESSED_DIR / "audio_preprocessing_metadata.csv" )

    SEGMENT_METADATA_PATH = ( PROCESSED_DIR / "segment_metadata.csv" )

    # Verify that the required preprocessing outputs exist.
    for required_path in [PREPROCESSED_AUDIO_PATH, AUDIO_PREPROCESSING_METADATA_PATH]:
        if not required_path.is_file():
            raise FileNotFoundError(f'Required preprocessing file not found: {required_path}')

    # Load the standardized waveform collection in read-only mode.
    standardized_waveforms = np.load(PREPROCESSED_AUDIO_PATH, mmap_mode='r', allow_pickle=False)

    # Load the recording-level preprocessing metadata.
    segmentation_recordings_df = pd.read_csv(AUDIO_PREPROCESSING_METADATA_PATH)

    # Sort the metadata according to the waveform array row indices.
    segmentation_recordings_df = ( segmentation_recordings_df.sort_values('waveform_index').reset_index(drop=True)
    )

    # Retrieve the predefined segmentation configuration.
    SEGMENTATION_SAMPLE_RATE = int(PREPROCESSING_CONFIG['sample_rate'])

    SEGMENTATION_RECORDING_DURATION = float(PREPROCESSING_CONFIG['recording_duration'])

    SEGMENTATION_DURATION = float(PREPROCESSING_CONFIG['segment_duration'])

    SEGMENTATION_OVERLAP = float(PREPROCESSING_CONFIG['segment_overlap'])

    SEGMENTATION_RECORDING_SAMPLES = int(round(SEGMENTATION_SAMPLE_RATE * SEGMENTATION_RECORDING_DURATION))

    SEGMENTATION_SEGMENT_SAMPLES = int(round(SEGMENTATION_SAMPLE_RATE * SEGMENTATION_DURATION))

    SEGMENTATION_STEP_SAMPLES = int(round(SEGMENTATION_SEGMENT_SAMPLES * (1 - SEGMENTATION_OVERLAP)))

    # The shared-memory reshape strategy requires non-overlapping
    # segments and exact divisibility of the recording length.
    if SEGMENTATION_SEGMENT_SAMPLES <= 0:
        raise ValueError("Segment length must be positive.")

    if SEGMENTATION_OVERLAP != 0:
        raise ValueError('The current shared-memory segmentation strategy requires zero segment overlap.')

    if ( SEGMENTATION_RECORDING_SAMPLES % SEGMENTATION_SEGMENT_SAMPLES != 0 ):
        raise ValueError('The recording length must be exactly divisible by the segment length.')

    SEGMENTATION_SEGMENTS_PER_RECORDING = ( SEGMENTATION_RECORDING_SAMPLES // SEGMENTATION_SEGMENT_SAMPLES )

    N_SEGMENTATION_RECORDINGS = len(segmentation_recordings_df)

    N_EXPECTED_SEGMENTS = ( N_SEGMENTATION_RECORDINGS * SEGMENTATION_SEGMENTS_PER_RECORDING )

    EXPECTED_SEGMENTED_WAVEFORM_SHAPE = ( N_EXPECTED_SEGMENTS, SEGMENTATION_SEGMENT_SAMPLES )

    SEGMENTATION_GENRES = sorted(segmentation_recordings_df['genre'].unique())

    # Estimate the additional storage that would be required
    # if the segmented waveforms were physically duplicated.
    duplicated_waveform_storage_gib = (
        N_EXPECTED_SEGMENTS * SEGMENTATION_SEGMENT_SAMPLES * np.dtype('float32').itemsize / 1024 ** 3 )

    segmentation_configuration_df = pd.DataFrame( [ ("number_of_recordings", N_SEGMENTATION_RECORDINGS),
            ("number_of_genres", len(SEGMENTATION_GENRES)), ("sample_rate", SEGMENTATION_SAMPLE_RATE),
            ("recording_duration_seconds", SEGMENTATION_RECORDING_DURATION),
            ("recording_samples", SEGMENTATION_RECORDING_SAMPLES),
            ("segment_duration_seconds", SEGMENTATION_DURATION),
            ("segment_samples", SEGMENTATION_SEGMENT_SAMPLES), ("segment_overlap", SEGMENTATION_OVERLAP),
            ("segment_step_samples", SEGMENTATION_STEP_SAMPLES),
            ("segments_per_recording", SEGMENTATION_SEGMENTS_PER_RECORDING),
            ("expected_total_segments", N_EXPECTED_SEGMENTS),
            ("expected_segmented_shape", EXPECTED_SEGMENTED_WAVEFORM_SHAPE),
            ("waveform_dtype", str(standardized_waveforms.dtype)),
            ("avoided_waveform_duplication_gib", duplicated_waveform_storage_gib),
            ("storage_strategy", "Shared-memory NumPy view") ], columns=["Parameter", "Value"] )

    print("\nAUDIO SEGMENTATION CONFIGURATION")
    display(segmentation_configuration_df)

    # 2.7.2. INPUT WAVEFORM AND RECORDING METADATA VALIDATION

    required_recording_columns = [ "waveform_index", "recording_id", "genre", "acoustic_group_id",
        "redundancy_component_id", "curation_status", "processed_n_samples", "processed_duration_seconds",
        "padded_samples", "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
        "fallback_partition", "benchmark_eligible" ]

    # Require all experimental run assignments.
    experimental_run_columns = [f'protocol_a_run_{run}' for run in range(1, 6)] + [f'protocol_b_run_{run}' for run in range(1, 6)]

    required_recording_columns += experimental_run_columns

    missing_recording_columns = [ column for column in required_recording_columns
        if column not in segmentation_recordings_df.columns ]

    if missing_recording_columns:
        raise KeyError(f'Missing required recording metadata columns: {missing_recording_columns}')

    # Validate integer-valued waveform indices and padding counts.
    for column in ["waveform_index", "padded_samples"]:
        numeric_values = pd.to_numeric(segmentation_recordings_df[column], errors='raise').to_numpy(dtype=np.float64)
        if ( not np.isfinite(numeric_values).all() or not np.equal(numeric_values, np.floor(numeric_values)).all()
        ):
            raise ValueError(f'Invalid integer-valued metadata column: {column}')
        segmentation_recordings_df[column] = ( numeric_values.astype(np.int64) )

    # Compare the loaded metadata with the authoritative manifest.
    manifest_reference = ( partition_manifest_df.sort_values('recording_id').reset_index(drop=True) )

    loaded_manifest = ( segmentation_recordings_df.sort_values('recording_id').reset_index(drop=True) )

    manifest_comparison_columns = [ "recording_id", "genre", "acoustic_group_id", "redundancy_component_id",
        "curation_status", "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
        "fallback_partition", "benchmark_eligible" ] + experimental_run_columns

    # Compare actual values without requiring identical Pandas dtypes.
    recording_manifest_preserved = ( len(manifest_reference) == len(loaded_manifest) and all(
            np.array_equal(manifest_reference[column].to_numpy(), loaded_manifest[column].to_numpy())
            for column in manifest_comparison_columns ) )

    segmentation_input_checks = { "Nonempty recording metadata": N_SEGMENTATION_RECORDINGS > 0,
        "Unique recording identifiers": segmentation_recordings_df['recording_id'].is_unique,
        "Unique waveform indices": segmentation_recordings_df['waveform_index'].is_unique,
        "Continuous waveform indices": np.array_equal( segmentation_recordings_df['waveform_index'].to_numpy(),
                np.arange(N_SEGMENTATION_RECORDINGS) ), "Correct standardized waveform dimensions":
            standardized_waveforms.shape == (N_SEGMENTATION_RECORDINGS, SEGMENTATION_RECORDING_SAMPLES),
        "Correct waveform numerical representation": standardized_waveforms.dtype == np.dtype("float32"),
        "Read-only waveform representation": not standardized_waveforms.flags.writeable,
        "Memory-mapped waveform representation": isinstance(standardized_waveforms, np.memmap),
        "Contiguous waveform representation": standardized_waveforms.flags.c_contiguous,
        "Complete required recording metadata":
            not segmentation_recordings_df[required_recording_columns].isna().any().any(),
        "Correct recording waveform lengths":
            segmentation_recordings_df['processed_n_samples'].eq(SEGMENTATION_RECORDING_SAMPLES).all(),
        "Correct recording durations": np.allclose(
                segmentation_recordings_df['processed_duration_seconds'].to_numpy(),
                SEGMENTATION_RECORDING_DURATION ), "All expected musical genres are represented":
            len(SEGMENTATION_GENRES) == PREPROCESSING_CONFIG['expected_num_classes'],
        "Valid recording-level padding counts":
            segmentation_recordings_df['padded_samples'].between(0, SEGMENTATION_RECORDING_SAMPLES).all(),
        "Only retained recordings are included":
            segmentation_recordings_df['curation_status'].isin(['retained_unique', 'retained_representative']).all(),
        "Recording and experimental metadata preserved": recording_manifest_preserved }

    segmentation_input_validation_df = pd.DataFrame(
        [{'Validation check': check, 'Passed': bool(result)} for check, result in segmentation_input_checks.items()]
    )

    print("\nINPUT WAVEFORM AND METADATA VALIDATION")
    display(segmentation_input_validation_df)

    failed_segmentation_input_checks = (
        segmentation_input_validation_df.loc[~segmentation_input_validation_df['Passed'], 'Validation check'].tolist()
    )

    print( f"Passed input checks: " f"{segmentation_input_validation_df['Passed'].sum()}/"
        f"{len(segmentation_input_validation_df)}" )

    if failed_segmentation_input_checks:
        raise RuntimeError(f'Segmentation input validation failed: {failed_segmentation_input_checks}')

    # 2.7.3. REUSABLE AUDIO SEGMENTATION FUNCTIONS

    # 2.7.4. SYNTHETIC SEGMENTATION VALIDATION

    print("\n" + "=" * 65)
    print("SYNTHETIC SEGMENTATION VALIDATION")

    # Create two synthetic recordings containing known
    # sequential waveform sample values.
    synthetic_recordings = np.arange(24, dtype=np.float32).reshape(2, 12)

    synthetic_segment_samples = 4

    synthetic_segments = create_segmented_waveform_view(synthetic_recordings, synthetic_segment_samples)

    expected_synthetic_segments = np.array(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]],
        dtype=np.float32 )

    # Verify sample boundaries using a synthetic sampling
    # rate of four samples per second.
    synthetic_boundaries = calculate_segment_boundaries(segment_index=2, segment_samples=4, sample_rate=4)

    # Simulate a 12-sample recording containing two
    # artificially appended zero-valued samples.
    synthetic_padding_counts = [ calculate_recording_padding_in_segment( start_sample=k * 4,
            end_sample=(k + 1) * 4, recording_samples=12, recording_padding_samples=2 ) for k in range(3) ]

    synthetic_segmentation_checks = { "Correct segment dimensions": synthetic_segments.shape == (6, 4),
        "Correct number of segments": len(synthetic_segments) == 6, "Correct temporal sample ordering":
            np.array_equal(synthetic_segments, expected_synthetic_segments), "Correct temporal boundaries":
            synthetic_boundaries == { "start_sample": 8, "end_sample": 12, "start_time_seconds": 2.0,
                "end_time_seconds": 3.0 }, "No duplicated or missing boundary samples":
            np.array_equal(synthetic_segments.ravel(), synthetic_recordings.ravel()),
        "Complete reconstruction of original recordings":
            np.array_equal(synthetic_segments.reshape(synthetic_recordings.shape), synthetic_recordings),
        "Shared waveform memory": np.shares_memory(synthetic_recordings, synthetic_segments),
        "Correct segment-level padding distribution": synthetic_padding_counts == [0, 0, 2],
        "Complete artificial padding preservation": sum(synthetic_padding_counts) == 2 }

    synthetic_segmentation_validation_df = pd.DataFrame( [ {'Validation check': check, 'Passed': bool(result)}
            for check, result in synthetic_segmentation_checks.items() ] )

    display(synthetic_segmentation_validation_df)

    print( f"Passed synthetic checks: " f"{synthetic_segmentation_validation_df['Passed'].sum()}/"
        f"{len(synthetic_segmentation_validation_df)}" )

    if not synthetic_segmentation_validation_df['Passed'].all():
        raise RuntimeError('Synthetic segmentation validation failed.')

    print("\nSynthetic recording representation:")
    display(pd.DataFrame(synthetic_recordings))

    print("\nSynthetic segmented representation:")
    display(pd.DataFrame(synthetic_segments))

    print("\nInput and synthetic segmentation validation completed.")

    # ---- Source notebook code cell 19 ----
    print("\n[Preprocessing stage 19]", flush=True)
    # 2.7.5. COMPLETE DATASET AUDIO SEGMENTATION

    print("COMPLETE DATASET AUDIO SEGMENTATION")

    segment_generation_start_time = perf_counter()

    # Create a logical three-dimensional recording-level view.
    recording_segment_view = standardized_waveforms.reshape( N_SEGMENTATION_RECORDINGS,
        SEGMENTATION_SEGMENTS_PER_RECORDING, SEGMENTATION_SEGMENT_SAMPLES )

    # Create the corresponding two-dimensional segment-level view.
    segmented_waveforms = create_segmented_waveform_view(standardized_waveforms, SEGMENTATION_SEGMENT_SAMPLES)

    # Verify that both representations share the original waveform data.
    if not np.shares_memory(standardized_waveforms, recording_segment_view):
        raise RuntimeError('The recording-level segment view does not share memory.')

    print(f'Original waveform shape:       {standardized_waveforms.shape}')

    print(f'Recording-level segment shape: {recording_segment_view.shape}')

    print(f'Segment-level waveform shape:  {segmented_waveforms.shape}')

    print(f'Waveform numerical precision:  {segmented_waveforms.dtype}')

    print(f'Shared waveform memory:        {np.shares_memory(standardized_waveforms, segmented_waveforms)}')

    print(f'Additional physical waveform copies: None')

    # 2.7.6. SEGMENT-LEVEL METADATA GENERATION

    # Repeat each recording metadata row once per audio segment.
    # This preserves the recording-level experimental assignments.
    repeated_recording_indices = np.repeat( np.arange(N_SEGMENTATION_RECORDINGS),
        SEGMENTATION_SEGMENTS_PER_RECORDING )

    segment_metadata_df = (
        segmentation_recordings_df.iloc[repeated_recording_indices].copy().reset_index(drop=True) )

    # Assign a continuous global segment index.
    segment_metadata_df["segment_index"] = np.arange(N_EXPECTED_SEGMENTS, dtype=np.int64)

    # Assign a zero-based temporal segment index within each recording.
    segment_metadata_df['segment_index_within_recording'] = np.tile(np.arange(SEGMENTATION_SEGMENTS_PER_RECORDING, dtype=np.int64), N_SEGMENTATION_RECORDINGS)

    # Generate unique segment identifiers.
    segment_metadata_df["segment_id"] = [ f"{recording_id}::segment_{segment_number:02d}"
        for recording_id, segment_number in zip( segment_metadata_df["recording_id"],
            segment_metadata_df['segment_index_within_recording'] ) ]

    # Calculate inclusive start and exclusive end sample boundaries.
    segment_metadata_df["start_sample"] = (
        segment_metadata_df['segment_index_within_recording'] * SEGMENTATION_STEP_SAMPLES )

    segment_metadata_df["end_sample"] = ( segment_metadata_df['start_sample'] + SEGMENTATION_SEGMENT_SAMPLES )

    # Convert sample boundaries into temporal boundaries.
    segment_metadata_df["start_time_seconds"] = ( segment_metadata_df['start_sample'] / SEGMENTATION_SAMPLE_RATE )

    segment_metadata_df["end_time_seconds"] = ( segment_metadata_df['end_sample'] / SEGMENTATION_SAMPLE_RATE )

    segment_metadata_df["segment_duration_seconds"] = ( SEGMENTATION_DURATION )

    segment_metadata_df["segment_n_samples"] = ( SEGMENTATION_SEGMENT_SAMPLES )

    segment_metadata_df["segment_sample_rate"] = ( SEGMENTATION_SAMPLE_RATE )

    segment_metadata_df["segment_dtype"] = str(segmented_waveforms.dtype)

    # Reorganize the metadata columns for easier inspection.
    priority_segment_columns = [ "segment_index", "segment_id", "recording_id", "genre", "waveform_index",
        "segment_index_within_recording", "acoustic_group_id", "redundancy_component_id", "start_sample",
        "end_sample", "start_time_seconds", "end_time_seconds", "segment_duration_seconds", "segment_n_samples",
        "segment_sample_rate", "segment_dtype" ]

    remaining_segment_columns = [ column for column in segment_metadata_df.columns
        if column not in priority_segment_columns ]

    segment_metadata_df = segment_metadata_df[priority_segment_columns + remaining_segment_columns]

    print("\nSEGMENT METADATA PREVIEW")

    display( segment_metadata_df[ [ "segment_index", "segment_id", "genre", "waveform_index",
                "segment_index_within_recording", "start_sample", "end_sample", "start_time_seconds",
                "end_time_seconds" ] ].head(12) )

    # 2.7.7. RECORDING-LEVEL PADDING PROPAGATION

    # Determine the beginning of the artificial padded region
    # within each standardized recording.
    padding_start_samples = (
        SEGMENTATION_RECORDING_SAMPLES - segment_metadata_df['padded_samples'].to_numpy(dtype=np.int64) )

    segment_start_samples = segment_metadata_df['start_sample'].to_numpy(dtype=np.int64)

    segment_end_samples = segment_metadata_df['end_sample'].to_numpy(dtype=np.int64)

    # Calculate the intersection between each segment and
    # the recording-level artificial padded region.
    segment_padding_samples = np.maximum( 0, np.minimum(segment_end_samples, SEGMENTATION_RECORDING_SAMPLES)
        - np.maximum(segment_start_samples, padding_start_samples) )

    segment_metadata_df['recording_padding_samples_in_segment'] = segment_padding_samples

    segment_metadata_df['recording_padding_percentage_in_segment'] = (
        segment_padding_samples / SEGMENTATION_SEGMENT_SAMPLES * 100 )

    segment_metadata_df['contains_recording_padding'] = segment_padding_samples > 0

    padded_segments_df = segment_metadata_df.loc[segment_metadata_df['contains_recording_padding']].copy()

    print("\nRECORDING-LEVEL PADDING PROPAGATION")

    print(f'Segments containing recording-level padding: {len(padded_segments_df):,}')

    print(f'Total propagated artificial padding samples: {segment_padding_samples.sum():,}')

    print( f"Total propagated artificial padding duration: "
        f"{segment_padding_samples.sum() / SEGMENTATION_SAMPLE_RATE:.6f} s" )

    display( padded_segments_df[ [ "segment_id", "genre", "segment_index_within_recording",
                "recording_padding_samples_in_segment", "recording_padding_percentage_in_segment" ] ] )

    # 2.7.8. SEGMENT-LEVEL WAVEFORM INTEGRITY ASSESSMENT

    print("\n" + "=" * 65)
    print("SEGMENT-LEVEL WAVEFORM INTEGRITY ASSESSMENT")

    # Process segments in small batches to limit temporary
    # memory allocations during numerical inspection.
    SEGMENT_VALIDATION_BATCH_SIZE = 64

    segment_peak_amplitudes = np.empty(N_EXPECTED_SEGMENTS, dtype=np.float64)

    segment_mean_absolute_amplitudes = np.empty(N_EXPECTED_SEGMENTS, dtype=np.float64)

    segment_rms_values = np.empty(N_EXPECTED_SEGMENTS, dtype=np.float64)

    segment_signal_std_values = np.empty(N_EXPECTED_SEGMENTS, dtype=np.float64)

    segment_finite_flags = np.empty(N_EXPECTED_SEGMENTS, dtype=bool)

    segment_silent_flags = np.empty(N_EXPECTED_SEGMENTS, dtype=bool)

    n_inspected_segments = 0

    segment_integrity_start_time = perf_counter()

    for batch_start in progress_bar( range(0, N_EXPECTED_SEGMENTS, SEGMENT_VALIDATION_BATCH_SIZE),
        desc="Inspecting audio segments", unit="batch" ):
        batch_end = min(batch_start + SEGMENT_VALIDATION_BATCH_SIZE, N_EXPECTED_SEGMENTS)

        # Access only the required segment batch.
        segment_batch = segmented_waveforms[batch_start:batch_end]

        # Use float64 for descriptive statistical calculations.
        # The stored waveform representation remains float32.
        batch_float64 = np.asarray(segment_batch, dtype=np.float64)

        # Verify that every waveform sample is finite.
        segment_finite_flags[batch_start:batch_end] = np.isfinite(batch_float64).all(axis=1)

        # Identify entirely silent segments.
        segment_silent_flags[batch_start:batch_end] = ~np.any(batch_float64 != 0, axis=1)

        # Calculate absolute amplitude statistics.
        batch_absolute = np.abs(batch_float64)
        segment_peak_amplitudes[batch_start:batch_end] = np.max(batch_absolute, axis=1)
        segment_mean_absolute_amplitudes[batch_start:batch_end] = np.mean(batch_absolute, axis=1)

        # Calculate the Root Mean Square amplitude.
        segment_rms_values[batch_start:batch_end] = np.sqrt(np.mean(np.square(batch_float64), axis=1))

        # Calculate the population standard deviation.
        segment_signal_std_values[batch_start:batch_end] = np.std(batch_float64, axis=1, ddof=0)
        n_inspected_segments += ( batch_end - batch_start )

        # Release temporary batch-level arrays.
        del segment_batch
        del batch_float64
        del batch_absolute

    segment_integrity_execution_seconds = ( perf_counter() - segment_integrity_start_time )

    # Associate the calculated statistics with each segment.
    segment_metadata_df['segment_peak_amplitude'] = segment_peak_amplitudes

    segment_metadata_df['segment_mean_absolute_amplitude'] = segment_mean_absolute_amplitudes

    segment_metadata_df['segment_rms'] = segment_rms_values

    segment_metadata_df['segment_signal_std'] = segment_signal_std_values

    segment_metadata_df['segment_all_finite'] = segment_finite_flags

    segment_metadata_df['segment_is_silent'] = segment_silent_flags

    silent_segments_df = segment_metadata_df.loc[segment_metadata_df['segment_is_silent']].copy()

    nonfinite_segments_df = segment_metadata_df.loc[~segment_metadata_df['segment_all_finite']].copy()

    print("\nSEGMENT INTEGRITY SUMMARY")

    print(f'Inspected segments:    {n_inspected_segments:,}')

    print(f'Finite segments:       {segment_finite_flags.sum():,}')

    print(f'Non-finite segments:   {len(nonfinite_segments_df):,}')

    print(f'Entirely silent segments: {len(silent_segments_df):,}')

    print(f'Integrity inspection time: {segment_integrity_execution_seconds:.2f} seconds')

    if not nonfinite_segments_df.empty:
        display(nonfinite_segments_df[['segment_id', 'recording_id', 'genre']])
        raise RuntimeError('Non-finite waveform samples were detected.')

    if not silent_segments_df.empty:
        print('\nWARNING: Entirely silent segments were identified.')
        display(
            silent_segments_df[['segment_id', 'recording_id', 'genre', 'start_time_seconds', 'end_time_seconds']]
        )
        print( "Silent segments have not been removed. " "An explicit methodological decision is required "
            "before feature extraction." )

    print("\nSEGMENT-LEVEL ACOUSTIC STATISTICS")

    segment_acoustic_statistics_columns = [ "segment_peak_amplitude", "segment_mean_absolute_amplitude",
        "segment_rms", "segment_signal_std" ]

    display(segment_metadata_df[segment_acoustic_statistics_columns].describe().T.round(6))

    segment_generation_execution_seconds = ( perf_counter() - segment_generation_start_time )

    print(f'\nSegment generation and inspection time: {segment_generation_execution_seconds:.2f} seconds')

    # ---- Source notebook code cell 20 ----
    print("\n[Preprocessing stage 20]", flush=True)
    # 2.7.9. GENRE-LEVEL SEGMENTATION ANALYSIS

    print("GENRE-LEVEL SEGMENTATION ANALYSIS")

    recording_counts_by_genre = ( segmentation_recordings_df.groupby('genre').size().rename('recordings') )

    segment_counts_by_genre = ( segment_metadata_df.groupby('genre').size().rename('segments') )

    genre_segmentation_summary_df = pd.concat([recording_counts_by_genre, segment_counts_by_genre], axis=1)

    genre_segmentation_summary_df['expected_segments'] = (
        genre_segmentation_summary_df['recordings'] * SEGMENTATION_SEGMENTS_PER_RECORDING )

    genre_segmentation_summary_df['segments_per_recording'] = (
        genre_segmentation_summary_df['segments'] / genre_segmentation_summary_df['recordings'] )

    genre_segmentation_summary_df['recording_percentage'] = (
        genre_segmentation_summary_df['recordings'] / N_SEGMENTATION_RECORDINGS * 100 )

    genre_segmentation_summary_df['segment_percentage'] = (
        genre_segmentation_summary_df['segments'] / N_EXPECTED_SEGMENTS * 100 )

    genre_segmentation_summary_df['distribution_preserved'] = np.isclose(
        genre_segmentation_summary_df['recording_percentage'], genre_segmentation_summary_df['segment_percentage']
    )

    display(genre_segmentation_summary_df.round(6))

    # Calculate descriptive segment-level acoustic statistics.
    genre_segment_acoustic_summary_df = ( segment_metadata_df.groupby('genre').agg(
            segments=("segment_id", "size"), mean_peak_amplitude=( "segment_peak_amplitude", "mean" ),
            mean_absolute_amplitude=( "segment_mean_absolute_amplitude", "mean" ),
            mean_rms=("segment_rms", "mean"), median_rms=("segment_rms", "median"),
            rms_std=("segment_rms", "std"), mean_signal_std=("segment_signal_std", "mean"),
            silent_segments=("segment_is_silent", "sum"), padded_segments=( "contains_recording_padding", "sum" )
        ) )

    print("\nGENRE-LEVEL SEGMENT ACOUSTIC STATISTICS")

    display(genre_segment_acoustic_summary_df.round(6))

    # 2.7.10. EXPERIMENTAL PARTITION PRESERVATION

    print("\n" + "=" * 65)
    print("EXPERIMENTAL PARTITION PRESERVATION")

    # Validate the actual experimental partitions associated
    # with all candidate training and evaluation protocols.
    segment_partition_columns = ( experimental_run_columns + ['fallback_partition'] )

    expected_partition_labels = {'train', 'validation', 'test'}

    segment_partition_validation_rows = []
    segment_partition_summary_rows = []

    for partition_column in segment_partition_columns:

        # Verify that all segments belonging to the same
        # recording remain in the same experimental partition.
        recording_partition_counts = (
            segment_metadata_df.groupby('recording_id')[partition_column].nunique(dropna=False) )
        recording_partition_integrity = ( recording_partition_counts.eq(1).all() )

        # Verify that all recordings and segments belonging
        # to the same acoustic group remain together.
        acoustic_group_partition_counts = (
            segment_metadata_df.groupby('acoustic_group_id')[partition_column].nunique(dropna=False) )
        acoustic_group_partition_integrity = ( acoustic_group_partition_counts.eq(1).all() )

        # Compare segment-level partition labels directly
        # with the original recording-level assignments.
        expected_partition_values = np.repeat( segmentation_recordings_df[partition_column].to_numpy(),
            SEGMENTATION_SEGMENTS_PER_RECORDING )
        actual_partition_values = ( segment_metadata_df[partition_column].to_numpy() )
        partition_assignments_preserved = np.array_equal(expected_partition_values, actual_partition_values)
        valid_partition_labels = (
            set(segment_metadata_df[partition_column].unique()) == expected_partition_labels )
        partition_segment_counts = ( segment_metadata_df[partition_column].value_counts() )
        partition_recording_counts = ( segmentation_recordings_df[partition_column].value_counts() )

        # Verify that every partition contains exactly
        # ten segments per assigned recording.
        partition_counts_preserved = all( partition_segment_counts.get(label, 0) ==
            partition_recording_counts.get(label, 0) * SEGMENTATION_SEGMENTS_PER_RECORDING
            for label in expected_partition_labels )
        partition_checks = { "Recording-level integrity": recording_partition_integrity,
            "Acoustic group-level integrity": acoustic_group_partition_integrity,
            "Original assignments preserved": partition_assignments_preserved, "Valid partition labels":
                valid_partition_labels, "Expected partition segment counts": partition_counts_preserved }
        for check_name, result in partition_checks.items():
            segment_partition_validation_rows.append(
                {'Experimental partition': partition_column, 'Validation check': check_name, 'Passed': bool(result)}
            )
        segment_partition_summary_rows.append( { "Experimental partition": partition_column,
                "Train recordings": int(partition_recording_counts.get('train', 0)),
                "Validation recordings": int(partition_recording_counts.get('validation', 0)),
                "Test recordings": int(partition_recording_counts.get('test', 0)),
                "Train segments": int(partition_segment_counts.get('train', 0)),
                "Validation segments": int(partition_segment_counts.get('validation', 0)),
                "Test segments": int(partition_segment_counts.get('test', 0)),
                "All checks passed": all(partition_checks.values()) } )

    segment_partition_validation_df = pd.DataFrame(segment_partition_validation_rows)

    segment_partition_summary_df = pd.DataFrame(segment_partition_summary_rows)

    display(segment_partition_summary_df)

    print( f"\nPassed experimental partition checks: " f"{segment_partition_validation_df['Passed'].sum()}/"
        f"{len(segment_partition_validation_df)}" )

    failed_segment_partition_checks = (
        segment_partition_validation_df.loc[~segment_partition_validation_df['Passed']] )

    if not failed_segment_partition_checks.empty:
        display(failed_segment_partition_checks)
        raise RuntimeError('Experimental partition preservation failed.')

    # Verify the remaining fold and benchmark assignments.
    additional_partition_columns = [ "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold",
        "benchmark_eligible" ]

    additional_partition_preservation = { column: np.array_equal( segment_metadata_df[column].to_numpy(),
            np.repeat(segmentation_recordings_df[column].to_numpy(), SEGMENTATION_SEGMENTS_PER_RECORDING) )
        for column in additional_partition_columns }

    additional_partition_preservation_df = pd.DataFrame( [ {'Metadata column': column, 'Preserved': bool(result)}
            for column, result in additional_partition_preservation.items() ] )

    print("\nADDITIONAL EXPERIMENTAL METADATA PRESERVATION")

    display(additional_partition_preservation_df)

    # 2.7.11. SEGMENTATION VISUALIZATIONS

    # Visualization 1: Temporal segmentation example

    # Select the first retained recording deterministically.
    example_recording = segmentation_recordings_df.iloc[0]

    example_waveform_index = int(example_recording['waveform_index'])

    example_waveform = standardized_waveforms[example_waveform_index]

    # Use a reduced number of plotting points while preserving
    # the local minimum and maximum amplitude envelopes.
    # This avoids plotting all 661,500 samples individually.
    PLOT_ENVELOPE_BLOCK_SIZE = 100

    n_complete_plot_blocks = ( len(example_waveform) // PLOT_ENVELOPE_BLOCK_SIZE )

    plot_block_samples = ( n_complete_plot_blocks * PLOT_ENVELOPE_BLOCK_SIZE )

    waveform_plot_blocks = example_waveform[:plot_block_samples].reshape( n_complete_plot_blocks,
        PLOT_ENVELOPE_BLOCK_SIZE )

    waveform_plot_min = waveform_plot_blocks.min(axis=1)

    waveform_plot_max = waveform_plot_blocks.max(axis=1)

    waveform_plot_times = (
        np.arange(n_complete_plot_blocks) * PLOT_ENVELOPE_BLOCK_SIZE + (PLOT_ENVELOPE_BLOCK_SIZE - 1) / 2
    ) / SEGMENTATION_SAMPLE_RATE

    # Include a final partial plotting block if necessary.
    if plot_block_samples < len(example_waveform):
        final_plot_block = example_waveform[plot_block_samples:]
        waveform_plot_min = np.append(waveform_plot_min, final_plot_block.min())
        waveform_plot_max = np.append(waveform_plot_max, final_plot_block.max())
        waveform_plot_times = np.append( waveform_plot_times,
            (plot_block_samples + (len(final_plot_block) - 1) / 2) / SEGMENTATION_SAMPLE_RATE )

    fig, ax = plt.subplots(figsize=(15, 4.5))

    ax.fill_between( waveform_plot_times, waveform_plot_min, waveform_plot_max, color="#4C72B0", alpha=0.85,
        linewidth=0 )

    for segment_number in range(SEGMENTATION_SEGMENTS_PER_RECORDING):
        start_time = ( segment_number * SEGMENTATION_DURATION )
        end_time = ( start_time + SEGMENTATION_DURATION )
        if segment_number % 2 == 0:
            ax.axvspan(start_time, end_time, color='#4C72B0', alpha=0.07)
        ax.axvline(start_time, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
        ax.text( (start_time + end_time) / 2, 0.96, f"S{segment_number:02d}", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9 )

    ax.axvline(SEGMENTATION_RECORDING_DURATION, color='black', linestyle='--', linewidth=0.8)

    ax.set_xlim(0, SEGMENTATION_RECORDING_DURATION)

    ax.set_xticks(np.arange(0, SEGMENTATION_RECORDING_DURATION + SEGMENTATION_DURATION, SEGMENTATION_DURATION))

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Waveform amplitude")

    ax.set_title( "Non-Overlapping Audio Segmentation Example\n" f"{example_recording['recording_id']}",
        fontweight="bold" )

    plt.tight_layout()
    save_current_figure()

    # Visualization 3: Segment-level RMS distribution

    fig, ax = plt.subplots(figsize=(13, 5.5))

    sns.boxplot( data=segment_metadata_df, x="genre", y="segment_rms", order=SEGMENTATION_GENRES, color="#4C72B0",
        showfliers=True, flierprops={'markersize': 2, 'alpha': 0.35}, ax=ax )

    ax.set_title('Segment-Level RMS Amplitude by Musical Genre', fontweight='bold')

    ax.set_xlabel("Musical genre")
    ax.set_ylabel("Root Mean Square amplitude")

    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    save_current_figure()

    # 2.7.12. CONSOLIDATED SEGMENTATION VALIDATION

    print("\n" + "=" * 65)
    print("CONSOLIDATED SEGMENTATION VALIDATION")

    # Verify the expected number of segments per recording.
    segments_per_recording_counts = ( segment_metadata_df.groupby('recording_id').size() )

    # Verify that each recording has the complete sequence
    # of expected temporal segment indices.
    expected_local_indices = np.arange(SEGMENTATION_SEGMENTS_PER_RECORDING)

    local_segment_indices_valid = all( np.array_equal(np.sort(group.to_numpy()), expected_local_indices)
        for _, group in segment_metadata_df.groupby('recording_id')['segment_index_within_recording'] )

    # Verify complete temporal recording coverage.
    temporal_coverage_df = ( segment_metadata_df.groupby('recording_id').agg(
            first_sample=("start_sample", "min"), final_sample=("end_sample", "max"),
            covered_samples=("segment_n_samples", "sum") ) )

    complete_temporal_coverage = ( temporal_coverage_df['first_sample'].eq(0).all()
        and temporal_coverage_df['final_sample'].eq(SEGMENTATION_RECORDING_SAMPLES).all()
        and temporal_coverage_df['covered_samples'].eq(SEGMENTATION_RECORDING_SAMPLES).all() )

    # Verify that consecutive segments have no gaps
    # and do not overlap.
    segment_boundary_differences = ( segment_metadata_df['start_sample'].to_numpy().reshape(
            N_SEGMENTATION_RECORDINGS, SEGMENTATION_SEGMENTS_PER_RECORDING )[:, 1:] -
        segment_metadata_df['end_sample'].to_numpy().reshape( N_SEGMENTATION_RECORDINGS,
            SEGMENTATION_SEGMENTS_PER_RECORDING )[:, :-1] )

    no_segment_gaps = np.all(segment_boundary_differences <= 0)

    no_segment_overlap = np.all(segment_boundary_differences >= 0)

    # Verify that the global segment index matches the
    # corresponding recording and temporal segment indices.
    expected_global_segment_indices = (
        segment_metadata_df['waveform_index'] * SEGMENTATION_SEGMENTS_PER_RECORDING
        + segment_metadata_df['segment_index_within_recording'] )

    # Verify the preservation of all original recording metadata.
    original_recording_columns = ( segmentation_recordings_df.columns.tolist() )

    all_recording_metadata_preserved = all( segment_metadata_df[column].reset_index(drop=True).equals(
            segmentation_recordings_df[column].iloc[repeated_recording_indices].reset_index(drop=True) )
        for column in original_recording_columns )

    # Verify the complete propagation of recording-level padding.
    padding_by_recording = (
        segment_metadata_df.groupby('recording_id')['recording_padding_samples_in_segment'].sum().sort_index() )

    expected_padding_by_recording = (
        segmentation_recordings_df.set_index('recording_id')['padded_samples'].sort_index() )

    padding_preserved_by_recording = np.array_equal( padding_by_recording.to_numpy(),
        expected_padding_by_recording.to_numpy() )

    # Verify the expected padding count for every segment
    # using the independently defined padding function.
    independent_padding_counts = np.array( [ calculate_recording_padding_in_segment( start_sample=int(start),
                end_sample=int(end), recording_samples=SEGMENTATION_RECORDING_SAMPLES,
                recording_padding_samples=int(padding) ) for start, end, padding in zip(
                segment_metadata_df["start_sample"], segment_metadata_df["end_sample"],
                segment_metadata_df["padded_samples"] ) ], dtype=np.int64 )

    # Verify that the artificially padded regions contain zeros.
    padding_values_are_zero = True

    for row in segmentation_recordings_df.loc[segmentation_recordings_df['padded_samples'] > 0].itertuples(index=False):
        waveform_index = int(row.waveform_index)
        padding_count = int(row.padded_samples)
        padded_waveform_region = standardized_waveforms[ waveform_index,
            SEGMENTATION_RECORDING_SAMPLES - padding_count: ]
        if not np.all(padded_waveform_region == 0):
            padding_values_are_zero = False
            break

    # Reconstruct the original recording-level array logically.
    reconstructed_waveform_view = ( segmented_waveforms.reshape(standardized_waveforms.shape) )

    # Validate sample-level correspondence for every recording.
    # Recording-level comparison avoids a large temporary array.
    all_waveform_samples_preserved = True

    for waveform_index in progress_bar( range(N_SEGMENTATION_RECORDINGS),
        desc="Verifying waveform reconstruction", unit="recording" ):
        if not np.array_equal(reconstructed_waveform_view[waveform_index], standardized_waveforms[waveform_index]):
            all_waveform_samples_preserved = False
            break

    # Verify the correspondence between direct waveform slicing
    # and the segment-level representation.
    direct_segment_access_valid = True

    for waveform_index in range(N_SEGMENTATION_RECORDINGS):
        first_segment_index = ( waveform_index * SEGMENTATION_SEGMENTS_PER_RECORDING )
        final_segment_index = ( first_segment_index + SEGMENTATION_SEGMENTS_PER_RECORDING - 1 )
        first_segment_matches = np.array_equal( segmented_waveforms[first_segment_index],
            standardized_waveforms[waveform_index, :SEGMENTATION_SEGMENT_SAMPLES] )
        final_segment_matches = np.array_equal( segmented_waveforms[final_segment_index],
            standardized_waveforms[waveform_index, -SEGMENTATION_SEGMENT_SAMPLES:] )
        if not (first_segment_matches and final_segment_matches):
            direct_segment_access_valid = False
            break

    segmentation_validation_checks = { "Expected total number of segments":
            len(segment_metadata_df) == N_EXPECTED_SEGMENTS, "Complete recording coverage":
            set(segment_metadata_df['recording_id']) == set(segmentation_recordings_df['recording_id']),
        "Expected segments per recording":
            segments_per_recording_counts.eq(SEGMENTATION_SEGMENTS_PER_RECORDING).all(),
        "Unique segment identifiers": segment_metadata_df["segment_id"].is_unique,
        "Unique global segment indices": segment_metadata_df["segment_index"].is_unique,
        "Continuous global segment indices":
            np.array_equal(segment_metadata_df['segment_index'].to_numpy(), np.arange(N_EXPECTED_SEGMENTS)),
        "Correct local segment index sequences": local_segment_indices_valid,
        "Correct global segment index mapping":
            segment_metadata_df['segment_index'].eq(expected_global_segment_indices).all(),
        "Correct segmented waveform dimensions": segmented_waveforms.shape == EXPECTED_SEGMENTED_WAVEFORM_SHAPE,
        "Correct segment numerical representation": segmented_waveforms.dtype == np.dtype("float32"),
        "Read-only segmented waveform representation": not segmented_waveforms.flags.writeable,
        "Shared waveform memory": np.shares_memory(standardized_waveforms, segmented_waveforms),
        "Correct total waveform sample count": segmented_waveforms.size == standardized_waveforms.size,
        "Correct segment waveform lengths":
            segment_metadata_df['segment_n_samples'].eq(SEGMENTATION_SEGMENT_SAMPLES).all(),
        "Correct segment sampling rate":
            segment_metadata_df['segment_sample_rate'].eq(SEGMENTATION_SAMPLE_RATE).all(),
        "Correct segment durations":
            np.allclose(segment_metadata_df['segment_duration_seconds'], SEGMENTATION_DURATION),
        "Correct segment start sample boundaries": segment_metadata_df['start_sample'].eq(
                segment_metadata_df['segment_index_within_recording'] * SEGMENTATION_STEP_SAMPLES ).all(),
        "Correct segment end sample boundaries":
            (segment_metadata_df['end_sample'] - segment_metadata_df['start_sample']).eq(SEGMENTATION_SEGMENT_SAMPLES).all(),
        "Valid segment sample boundary ranges": ( segment_metadata_df["start_sample"].ge(0)
                & segment_metadata_df['end_sample'].le(SEGMENTATION_RECORDING_SAMPLES) ).all(),
        "Correct temporal boundary conversion": np.allclose( segment_metadata_df["start_time_seconds"],
                segment_metadata_df['start_sample'] / SEGMENTATION_SAMPLE_RATE ) and np.allclose(
                segment_metadata_df["end_time_seconds"],
                segment_metadata_df['end_sample'] / SEGMENTATION_SAMPLE_RATE ),
        "Complete temporal recording coverage": complete_temporal_coverage,
        "No gaps between consecutive segments": no_segment_gaps, "No overlap between consecutive segments":
            no_segment_overlap, "Original waveform samples preserved": all_waveform_samples_preserved,
        "Correct direct segment access": direct_segment_access_valid, "All segment waveforms inspected":
            n_inspected_segments == N_EXPECTED_SEGMENTS, "All segment waveform samples finite":
            segment_metadata_df['segment_all_finite'].all(), "Finite segment acoustic statistics":
            np.isfinite(segment_metadata_df[segment_acoustic_statistics_columns].to_numpy()).all(),
        "Nonnegative segment acoustic statistics":
            (segment_metadata_df[segment_acoustic_statistics_columns] >= 0).all().all(),
        "All musical genres preserved":
            set(segment_metadata_df['genre']) == set(segmentation_recordings_df['genre']),
        "Expected genre-level segment counts":
            genre_segmentation_summary_df['segments'].eq(genre_segmentation_summary_df['expected_segments']).all(),
        "Genre-level relative frequencies preserved":
            genre_segmentation_summary_df['distribution_preserved'].all(), "All acoustic groups preserved":
            set(segment_metadata_df['acoustic_group_id']) == set(segmentation_recordings_df['acoustic_group_id']),
        "All recording metadata preserved": all_recording_metadata_preserved,
        "All experimental partition checks passed": segment_partition_validation_df['Passed'].all(),
        "Additional experimental metadata preserved": all(additional_partition_preservation.values()),
        "Valid segment-level padding counts":
            segment_metadata_df['recording_padding_samples_in_segment'].between(0, SEGMENTATION_SEGMENT_SAMPLES).all(),
        "Correct individual segment padding calculations":
            np.array_equal(segment_padding_samples, independent_padding_counts),
        "Recording-level padding preserved per recording": padding_preserved_by_recording,
        "Total artificial padding samples preserved":
            segment_padding_samples.sum() == segmentation_recordings_df['padded_samples'].sum(),
        "Artificial recording padding contains zero values": padding_values_are_zero,
        "Padding indicator consistency": np.array_equal(
                segment_metadata_df['contains_recording_padding'].to_numpy(), segment_padding_samples > 0 ),
        "All synthetic segmentation checks passed": synthetic_segmentation_validation_df['Passed'].all() }

    segmentation_validation_df = pd.DataFrame( [ {'Validation check': check, 'Passed': bool(result)}
            for check, result in segmentation_validation_checks.items() ] )

    display(segmentation_validation_df)

    print( f"Passed consolidated checks: " f"{segmentation_validation_df['Passed'].sum()}/"
        f"{len(segmentation_validation_df)}" )

    failed_segmentation_checks = ( segmentation_validation_df.loc[~segmentation_validation_df['Passed']] )

    if not failed_segmentation_checks.empty:
        display(failed_segmentation_checks)
        raise RuntimeError('Consolidated segmentation validation failed.')

    # Silent segments are treated as a separate methodological
    # review condition rather than being silently excluded.
    if not silent_segments_df.empty:
        raise RuntimeError( f"{len(silent_segments_df)} entirely silent segments "
            "require explicit review before publishing the " "validated segment metadata." )

    # 2.7.13. SEGMENT METADATA SERIALIZATION

    # Write the metadata to a temporary file before publishing
    # the final validated segment metadata manifest.
    temporary_segment_metadata_path = ( SEGMENT_METADATA_PATH.with_suffix(".tmp.csv") )

    segment_metadata_df.to_csv(temporary_segment_metadata_path, index=False)

    # Verify that the serialized metadata can be reloaded.
    reloaded_segment_metadata_df = pd.read_csv(temporary_segment_metadata_path)

    serialization_validation_columns = [ "segment_index", "segment_id", "recording_id", "genre", "waveform_index",
        "segment_index_within_recording", "acoustic_group_id", "start_sample", "end_sample",
        "recording_padding_samples_in_segment" ] + segment_partition_columns + additional_partition_columns

    serialized_metadata_valid = ( reloaded_segment_metadata_df.shape == segment_metadata_df.shape
        and list(reloaded_segment_metadata_df.columns) == list(segment_metadata_df.columns) and all(
            np.array_equal(reloaded_segment_metadata_df[column].to_numpy(), segment_metadata_df[column].to_numpy())
            for column in serialization_validation_columns ) )

    if not serialized_metadata_valid:
        temporary_segment_metadata_path.unlink(missing_ok=True)
        raise RuntimeError('Serialized segment metadata validation failed.')

    # Publish the validated segment metadata file.
    temporary_segment_metadata_path.replace(SEGMENT_METADATA_PATH)

    segment_metadata_storage_mib = ( SEGMENT_METADATA_PATH.stat().st_size / 1024 ** 2 )

    segmentation_total_execution_seconds = ( perf_counter() - segmentation_start_time )

    # 2.7.14. FINAL AUDIO SEGMENTATION SUMMARY

    print("\n" + "=" * 65)
    print("FINAL AUDIO SEGMENTATION SUMMARY")

    segmentation_summary = { "input_recordings": N_SEGMENTATION_RECORDINGS, "retained_genres":
            segment_metadata_df["genre"].nunique(), "retained_acoustic_groups":
            segment_metadata_df["acoustic_group_id"].nunique(), "sample_rate": SEGMENTATION_SAMPLE_RATE,
        "recording_duration_seconds": SEGMENTATION_RECORDING_DURATION, "segment_duration_seconds":
            SEGMENTATION_DURATION, "segment_samples": SEGMENTATION_SEGMENT_SAMPLES, "segment_step_samples":
            SEGMENTATION_STEP_SAMPLES, "segment_overlap": SEGMENTATION_OVERLAP, "segments_per_recording":
            SEGMENTATION_SEGMENTS_PER_RECORDING, "expected_total_segments": N_EXPECTED_SEGMENTS,
        "generated_total_segments": len(segment_metadata_df), "inspected_segments": n_inspected_segments,
        "finite_segments": int(segment_finite_flags.sum()), "entirely_silent_segments": len(silent_segments_df),
        "segments_containing_recording_padding": len(padded_segments_df), "total_recording_padding_samples":
            int(segment_padding_samples.sum()), "maximum_segment_padding_samples":
            int(segment_padding_samples.max()), "maximum_segment_padding_percentage":
            float(segment_metadata_df['recording_padding_percentage_in_segment'].max()),
        "segmented_waveform_shape": segmented_waveforms.shape, "waveform_dtype": str(segmented_waveforms.dtype),
        "total_waveform_samples": segmented_waveforms.size, "shared_waveform_memory":
            np.shares_memory(standardized_waveforms, segmented_waveforms), "additional_waveform_storage_gib": 0.0,
        "avoided_waveform_duplication_gib": duplicated_waveform_storage_gib, "segment_metadata_storage_mib":
            segment_metadata_storage_mib, "recording_metadata_preserved": bool(all_recording_metadata_preserved),
        "input_checks_passed": int(segmentation_input_validation_df['Passed'].sum()), "input_checks_total":
            len(segmentation_input_validation_df), "synthetic_checks_passed":
            int(synthetic_segmentation_validation_df['Passed'].sum()), "synthetic_checks_total":
            len(synthetic_segmentation_validation_df), "experimental_partition_checks_passed":
            int(segment_partition_validation_df['Passed'].sum()), "experimental_partition_checks_total":
            len(segment_partition_validation_df), "consolidated_checks_passed":
            int(segmentation_validation_df['Passed'].sum()), "consolidated_checks_total":
            len(segmentation_validation_df), "serialized_metadata_valid": bool(serialized_metadata_valid),
        "segment_integrity_inspection_seconds": segment_integrity_execution_seconds, "segment_generation_seconds":
            segment_generation_execution_seconds, "total_elapsed_seconds": segmentation_total_execution_seconds }

    segmentation_summary_df = pd.DataFrame(list(segmentation_summary.items()), columns=['Metric', 'Value'])

    display(segmentation_summary_df)

    print("\nOUTPUT FILES")

    print(f'Standardized waveform source: {PREPROCESSED_AUDIO_PATH}')

    print(f'Segment metadata: {SEGMENT_METADATA_PATH}')

    print(f'\nSegmented waveform shape: {segmented_waveforms.shape}')

    print(f'Segmented waveform dtype: {segmented_waveforms.dtype}')

    print(f'Segment metadata storage: {segment_metadata_storage_mib:.3f} MiB')

    print(f'Additional physical waveform storage: 0.000 GiB')

    print(f'Total elapsed time: {segmentation_total_execution_seconds:.2f} seconds')

    print("\nNo original audio files were modified or deleted.")
    print("No standardized waveform files were duplicated.")
    print("No experimental partition assignments were modified.")
    print("No additional waveform normalization was applied.")
    print("No data augmentation was applied.")

    print("\nAudio segmentation completed successfully.")

    # ---- Source notebook code cell 23 ----
    print("\n[Preprocessing stage 23]", flush=True)
    # 2.8.1. LOG-MEL FEATURE EXTRACTION CONFIGURATION AND INPUT VALIDATION

    from numpy.testing import assert_allclose

    feature_extraction_start_time = perf_counter()

    print("LOG-MEL SPECTROGRAM EXTRACTION")

    # Define input and output file paths

    WAVEFORM_SOURCE_PATH = PROCESSED_DIR / "preprocessed_audio.npy"

    FEATURE_INPUT_METADATA_PATH = ( PROCESSED_DIR / "segment_metadata.csv" )

    FEATURES_PATH = PROCESSED_DIR / "log_mel_features.npy"

    TEMP_FEATURES_PATH = ( PROCESSED_DIR / "log_mel_features.partial.npy" )

    FEATURE_METADATA_PATH = ( PROCESSED_DIR / "feature_extraction_metadata.csv" )

    TEMP_FEATURE_METADATA_PATH = ( PROCESSED_DIR / "feature_extraction_metadata.partial.csv" )

    FEATURE_SUMMARY_PATH = ( PROCESSED_DIR / "feature_extraction_summary.json" )

    # Recover the predefined feature extraction configuration

    FEATURE_SAMPLE_RATE = PREPROCESSING_CONFIG["sample_rate"]

    FEATURE_N_FFT = PREPROCESSING_CONFIG["n_fft"]

    FEATURE_WIN_LENGTH = PREPROCESSING_CONFIG["win_length"]

    FEATURE_HOP_LENGTH = PREPROCESSING_CONFIG["hop_length"]

    FEATURE_WINDOW = PREPROCESSING_CONFIG["window"]

    FEATURE_CENTER = PREPROCESSING_CONFIG["center"]

    FEATURE_PAD_MODE = PREPROCESSING_CONFIG["pad_mode"]

    FEATURE_N_MELS = PREPROCESSING_CONFIG["n_mels"]

    FEATURE_FMIN = PREPROCESSING_CONFIG["fmin"]

    FEATURE_FMAX = PREPROCESSING_CONFIG["fmax"]

    FEATURE_HTK = PREPROCESSING_CONFIG["htk"]

    FEATURE_MEL_NORM = PREPROCESSING_CONFIG["mel_norm"]

    FEATURE_POWER = PREPROCESSING_CONFIG["power"]

    FEATURE_DB_REF = PREPROCESSING_CONFIG["db_reference"]

    FEATURE_AMIN = PREPROCESSING_CONFIG["amin"]

    FEATURE_TOP_DB = PREPROCESSING_CONFIG["top_db"]

    FEATURE_DTYPE = np.dtype(PREPROCESSING_CONFIG['dtype'])

    FEATURE_CHANNELS = PREPROCESSING_CONFIG["input_channels"]

    FEATURE_VALIDATION_BATCH_SIZE = 64

    # Restrict BLAS threading for small repeated matrix products.
    # This avoids unnecessary thread-management overhead.

    FEATURE_BLAS_THREADS = 1

    # Numerical tolerance for floating-point comparisons.

    FEATURE_NUMERICAL_TOLERANCE = 1e-4

    # Verify that the required input files exist

    for required_path in [WAVEFORM_SOURCE_PATH, FEATURE_INPUT_METADATA_PATH]:
        if not required_path.is_file():
            raise FileNotFoundError(f'Required input file not found: {required_path}')

    # Load the standardized waveform collection

    feature_source_waveforms = np.load(WAVEFORM_SOURCE_PATH, mmap_mode='r', allow_pickle=False)

    # Load the authoritative segment metadata.

    feature_segment_metadata_df = pd.read_csv(FEATURE_INPUT_METADATA_PATH)

    # Preserve deterministic global segment ordering.

    feature_segment_metadata_df = (
        feature_segment_metadata_df.sort_values('segment_index').reset_index(drop=True) )

    # Derive expected feature dimensions

    FEATURE_N_RECORDINGS = feature_source_waveforms.shape[0]

    FEATURE_N_SEGMENTS = len(feature_segment_metadata_df)

    FEATURE_N_FREQUENCY_BINS = ( FEATURE_N_FFT // 2 + 1 )

    FEATURE_STFT_PADDING = ( FEATURE_N_FFT // 2 if FEATURE_CENTER else 0 )

    FEATURE_N_FRAMES = 1 + (SEGMENT_SAMPLES + 2 * FEATURE_STFT_PADDING - FEATURE_N_FFT) // FEATURE_HOP_LENGTH

    FEATURE_SPECTROGRAM_SHAPE = ( FEATURE_N_MELS, FEATURE_N_FRAMES )

    FEATURE_INPUT_SHAPE = ( FEATURE_N_MELS, FEATURE_N_FRAMES, FEATURE_CHANNELS )

    EXPECTED_FEATURE_ARRAY_SHAPE = ( FEATURE_N_SEGMENTS, *FEATURE_INPUT_SHAPE )

    # Define required experimental metadata

    feature_partition_columns = (
        [f'protocol_a_run_{i}' for i in range(1, 6)] + [f'protocol_b_run_{i}' for i in range(1, 6)]
        + ["fallback_partition"] )

    feature_required_metadata_columns = [ "segment_index", "segment_id", "recording_id", "genre",
        "waveform_index", "segment_index_within_recording", "start_sample", "end_sample", "acoustic_group_id",
        "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold", "benchmark_eligible",
        *feature_partition_columns ]

    missing_feature_metadata_columns = [ column for column in feature_required_metadata_columns
        if column not in feature_segment_metadata_df.columns ]

    if missing_feature_metadata_columns:
        raise RuntimeError(f'Missing required segment metadata columns: {missing_feature_metadata_columns}')

    # Reconstruct the segmented waveform representation

    # The existing waveform array can be reshaped without copying
    # its contents because the segments are consecutive and
    # non-overlapping.

    if ( SEGMENT_STEP != SEGMENT_SAMPLES or RECORDING_SAMPLES != SEGMENTS_PER_RECORDING * SEGMENT_SAMPLES ):
        raise RuntimeError('The shared-memory reshape requires complete non-overlapping segmentation.')

    feature_segment_waveforms = ( feature_source_waveforms.reshape(-1, SEGMENT_SAMPLES) )

    # Validate segment-to-waveform index correspondence

    expected_global_segment_indices = (
        feature_segment_metadata_df['waveform_index'].to_numpy(dtype=np.int64) * SEGMENTS_PER_RECORDING
        + feature_segment_metadata_df['segment_index_within_recording'].to_numpy(dtype=np.int64) )

    expected_start_samples = (
        feature_segment_metadata_df['segment_index_within_recording'].to_numpy(dtype=np.int64) * SEGMENT_STEP )

    expected_end_samples = ( expected_start_samples + SEGMENT_SAMPLES )

    # Calculate expected storage requirements

    expected_feature_values = int(np.prod(EXPECTED_FEATURE_ARRAY_SHAPE, dtype=np.int64))

    expected_feature_storage_bytes = ( expected_feature_values * FEATURE_DTYPE.itemsize )

    expected_feature_storage_mib = ( expected_feature_storage_bytes / 1024**2 )

    expected_feature_storage_gib = ( expected_feature_storage_bytes / 1024**3 )

    available_feature_disk_bytes = shutil.disk_usage(PROCESSED_DIR).free

    # Reserve additional space for metadata and temporary files.

    required_feature_disk_bytes = ( expected_feature_storage_bytes + 50 * 1024 ** 2 )

    # Validate input data and configuration

    feature_input_checks = { "Nonempty segment metadata": FEATURE_N_SEGMENTS > 0,
        "Expected number of retained recordings": FEATURE_N_RECORDINGS == N_CURATED_RECORDINGS,
        "Expected total number of audio segments":
            FEATURE_N_SEGMENTS == FEATURE_N_RECORDINGS * SEGMENTS_PER_RECORDING,
        "Correct standardized waveform dimensions":
            feature_source_waveforms.shape == (FEATURE_N_RECORDINGS, RECORDING_SAMPLES),
        "Correct segmented waveform dimensions":
            feature_segment_waveforms.shape == (FEATURE_N_SEGMENTS, SEGMENT_SAMPLES),
        "Correct waveform numerical representation": feature_segment_waveforms.dtype == FEATURE_DTYPE,
        "Read-only waveform representation": not feature_segment_waveforms.flags.writeable,
        "Memory-mapped waveform source": isinstance(feature_source_waveforms, np.memmap),
        "Shared waveform memory": np.shares_memory(feature_source_waveforms, feature_segment_waveforms),
        "Unique segment identifiers": feature_segment_metadata_df["segment_id"].is_unique,
        "Unique global segment indices": feature_segment_metadata_df["segment_index"].is_unique,
        "Continuous global segment indices":
            np.array_equal(feature_segment_metadata_df['segment_index'].to_numpy(), np.arange(FEATURE_N_SEGMENTS)),
        "Correct segment-to-waveform index mapping":
            np.array_equal(feature_segment_metadata_df['segment_index'].to_numpy(), expected_global_segment_indices),
        "Valid recording waveform indices":
            feature_segment_metadata_df['waveform_index'].between(0, FEATURE_N_RECORDINGS - 1).all(),
        "Valid recording-level segment indices":
            feature_segment_metadata_df['segment_index_within_recording'].between(0, SEGMENTS_PER_RECORDING - 1).all(),
        "Correct segment starting boundaries":
            np.array_equal(feature_segment_metadata_df['start_sample'].to_numpy(), expected_start_samples),
        "Correct segment ending boundaries":
            np.array_equal(feature_segment_metadata_df['end_sample'].to_numpy(), expected_end_samples),
        "Complete required metadata":
            not feature_segment_metadata_df[feature_required_metadata_columns].isna().any().any(),
        "All expected musical genres represented":
            feature_segment_metadata_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'],
        "Valid FFT and window dimensions": 0 < FEATURE_WIN_LENGTH <= FEATURE_N_FFT, "Valid STFT hop length":
            0 < FEATURE_HOP_LENGTH <= FEATURE_WIN_LENGTH, "Valid Mel frequency range":
            0 <= FEATURE_FMIN < FEATURE_FMAX <= FEATURE_SAMPLE_RATE / 2,
        "Valid logarithmic transformation parameters":
            FEATURE_DB_REF > 0 and FEATURE_AMIN > 0 and (FEATURE_TOP_DB > 0),
        "Expected power spectrogram exponent": FEATURE_POWER == 2.0, "Expected CNN channel dimension":
            FEATURE_CHANNELS == 1, "Expected individual CNN input dimensions": FEATURE_INPUT_SHAPE == INPUT_SHAPE,
        "Sufficient available disk space": available_feature_disk_bytes >= required_feature_disk_bytes }

    feature_input_validation_df = pd.DataFrame(feature_input_checks.items(), columns=['Validation check', 'Passed'])

    # Display feature extraction configuration

    feature_configuration_df = pd.DataFrame( { "Parameter": [ "number_of_recordings", "number_of_segments",
                "sample_rate", "samples_per_segment", "n_fft", "win_length", "hop_length", "window", "center",
                "pad_mode", "linear_frequency_bins", "n_mels", "fmin", "fmax", "htk", "mel_norm", "power",
                "db_reference", "amin", "top_db", "time_frames", "individual_input_shape",
                "expected_feature_array_shape", "dtype", "expected_feature_values", "expected_storage_mib",
                "available_disk_gib", "blas_threads", "feature_normalization" ], "Value": [ FEATURE_N_RECORDINGS,
                FEATURE_N_SEGMENTS, FEATURE_SAMPLE_RATE, SEGMENT_SAMPLES, FEATURE_N_FFT, FEATURE_WIN_LENGTH,
                FEATURE_HOP_LENGTH, FEATURE_WINDOW, FEATURE_CENTER, FEATURE_PAD_MODE, FEATURE_N_FREQUENCY_BINS,
                FEATURE_N_MELS, FEATURE_FMIN, FEATURE_FMAX, FEATURE_HTK, FEATURE_MEL_NORM, FEATURE_POWER,
                FEATURE_DB_REF, FEATURE_AMIN, FEATURE_TOP_DB, FEATURE_N_FRAMES, FEATURE_INPUT_SHAPE,
                EXPECTED_FEATURE_ARRAY_SHAPE, str(FEATURE_DTYPE), expected_feature_values,
                round(expected_feature_storage_mib, 4), round(available_feature_disk_bytes / 1024 ** 3, 4),
                FEATURE_BLAS_THREADS, "Not yet applied" ] } )

    print("\nFEATURE EXTRACTION CONFIGURATION")

    display(feature_configuration_df)

    print("\nINPUT VALIDATION")

    display(feature_input_validation_df)

    print(f'\nPassed input checks: {sum(feature_input_checks.values())}/{len(feature_input_checks)}')

    if not all(feature_input_checks.values()):
        failed_feature_input_checks = [name for name, passed in feature_input_checks.items() if not passed]
        raise RuntimeError(f'Feature extraction input validation failed: {failed_feature_input_checks}')

    print("\nFeature extraction inputs validated successfully.")

    # ---- Source notebook code cell 24 ----
    print("\n[Preprocessing stage 24]", flush=True)
    # 2.8.2. MEL FILTER BANK CONSTRUCTION AND VALIDATION

    print("MEL FILTER BANK CONSTRUCTION")

    mel_filter_start_time = perf_counter()

    # Construct the predefined Mel filter bank

    mel_filter_bank = librosa.filters.mel( sr=FEATURE_SAMPLE_RATE, n_fft=FEATURE_N_FFT, n_mels=FEATURE_N_MELS,
        fmin=FEATURE_FMIN, fmax=FEATURE_FMAX, htk=FEATURE_HTK, norm=FEATURE_MEL_NORM, dtype=np.float32 )

    # Prevent accidental modification of the filter coefficients.

    mel_filter_bank.setflags(write=False)

    # Recover linear-frequency bin centers

    fft_frequency_centers = librosa.fft_frequencies(sr=FEATURE_SAMPLE_RATE, n_fft=FEATURE_N_FFT)

    # Recover Mel filter boundary and center frequencies.

    mel_boundary_frequencies = librosa.mel_frequencies( n_mels=FEATURE_N_MELS + 2, fmin=FEATURE_FMIN,
        fmax=FEATURE_FMAX, htk=FEATURE_HTK )

    mel_center_frequencies = ( mel_boundary_frequencies[1:-1] )

    # Calculate filter-level descriptive information

    mel_filter_nonzero_bins = np.count_nonzero(mel_filter_bank > 0, axis=1)

    mel_filter_metadata_df = pd.DataFrame({ "mel_band_index": np.arange(FEATURE_N_MELS), "lower_frequency_hz":
            mel_boundary_frequencies[:-2], "center_frequency_hz": mel_center_frequencies, "upper_frequency_hz":
            mel_boundary_frequencies[2:], "nonzero_fft_bins": mel_filter_nonzero_bins, "maximum_filter_weight":
            mel_filter_bank.max(axis=1), "filter_weight_sum": mel_filter_bank.sum(axis=1) })

    # Validate the filter bank

    mel_filter_checks = { "Correct Mel filter bank dimensions":
            mel_filter_bank.shape == (FEATURE_N_MELS, FEATURE_N_FREQUENCY_BINS),
        "Correct filter numerical representation": mel_filter_bank.dtype == np.float32,
        "Finite filter coefficients": np.isfinite(mel_filter_bank).all(), "Nonnegative filter coefficients":
            (mel_filter_bank >= 0).all(), "All Mel filters contain nonzero coefficients":
            (mel_filter_nonzero_bins > 0).all(), "Correct number of FFT frequency bins":
            len(fft_frequency_centers) == FEATURE_N_FREQUENCY_BINS, "Strictly increasing Mel center frequencies":
            (np.diff(mel_center_frequencies) > 0).all(), "Correct minimum frequency boundary":
            np.isclose(mel_boundary_frequencies[0], FEATURE_FMIN), "Correct maximum frequency boundary":
            np.isclose(mel_boundary_frequencies[-1], FEATURE_FMAX),
        "Mel filter bank protected against modification": not mel_filter_bank.flags.writeable }

    mel_filter_validation_df = pd.DataFrame(mel_filter_checks.items(), columns=['Validation check', 'Passed'])

    print("\nMEL FILTER BANK SUMMARY")

    print(f"Filter bank shape: {mel_filter_bank.shape}")

    print(f"Filter bank dtype: {mel_filter_bank.dtype}")

    print(f'Filter bank storage: {mel_filter_bank.nbytes / 1024 ** 2:.4f} MiB')

    print(f'Minimum active FFT bins per filter: {mel_filter_nonzero_bins.min()}')

    print(f'Maximum active FFT bins per filter: {mel_filter_nonzero_bins.max()}')

    print("\nMEL FILTER METADATA PREVIEW")

    display(mel_filter_metadata_df.head(10))

    print("\nMEL FILTER BANK VALIDATION")

    display(mel_filter_validation_df)

    print(f'\nPassed Mel filter checks: {sum(mel_filter_checks.values())}/{len(mel_filter_checks)}')

    if not all(mel_filter_checks.values()):
        raise RuntimeError('Mel filter bank validation failed.')

    print(f'\nFilter bank construction time: {perf_counter() - mel_filter_start_time:.4f} seconds')

    # Visualize the Mel filter bank

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Display every fourth filter to improve readability.

    for mel_index in range(0, FEATURE_N_MELS, 4):
        axes[0].plot(fft_frequency_centers, mel_filter_bank[mel_index], linewidth=0.9, alpha=0.8)

    axes[0].set_title('Selected Triangular Mel Filters')

    axes[0].set_xlabel("Frequency (Hz)")

    axes[0].set_ylabel("Filter weight")

    axes[0].set_xlim(FEATURE_FMIN, FEATURE_FMAX)

    axes[0].grid(alpha=0.2)

    # Visualize the frequency-dependent Mel band spacing.

    axes[1].plot(np.arange(FEATURE_N_MELS), mel_center_frequencies, color='steelblue', linewidth=2)

    axes[1].axhline(1000, color='red', linestyle='--', linewidth=1, label='1,000 Hz')

    axes[1].set_title('Mel Band Center Frequencies')

    axes[1].set_xlabel("Mel band index")

    axes[1].set_ylabel("Center frequency (Hz)")

    axes[1].legend()

    axes[1].grid(alpha=0.2)

    fig.suptitle('Slaney Mel Filter Bank Representation', fontsize=15, fontweight='bold')

    plt.tight_layout()

    save_current_figure()

    print("\nMel filter bank constructed successfully.")

    # ---- Source notebook code cell 25 ----
    print("\n[Preprocessing stage 25]", flush=True)
    from src.features import extract_log_mel_spectrogram

    # ---- Source notebook code cell 26 ----
    print("\n[Preprocessing stage 26]", flush=True)
    # 2.8.4. SYNTHETIC LOG-MEL FEATURE EXTRACTION VALIDATION

    print("SYNTHETIC FEATURE EXTRACTION VALIDATION")

    # Generate controlled synthetic audio signals

    synthetic_time = ( np.arange(SEGMENT_SAMPLES, dtype=np.float64) / FEATURE_SAMPLE_RATE )

    synthetic_low_frequency = (0.5 * np.sin(2 * np.pi * 440 * synthetic_time)).astype(np.float32)

    synthetic_high_frequency = (0.5 * np.sin(2 * np.pi * 4000 * synthetic_time)).astype(np.float32)

    synthetic_lower_amplitude = (synthetic_low_frequency * 0.5).astype(np.float32)

    synthetic_silence = np.zeros(SEGMENT_SAMPLES, dtype=np.float32)

    synthetic_rng = np.random.default_rng(RANDOM_SEED)

    synthetic_noise = synthetic_rng.normal(loc=0.0, scale=0.1, size=SEGMENT_SAMPLES).astype(np.float32)

    # Extract synthetic Log-Mel spectrograms

    with threadpool_limits(limits=FEATURE_BLAS_THREADS, user_api='blas'):
        synthetic_low_log_mel = (
            extract_log_mel_spectrogram(synthetic_low_frequency, PREPROCESSING_CONFIG, mel_filter_bank) )
        synthetic_high_log_mel = (
            extract_log_mel_spectrogram(synthetic_high_frequency, PREPROCESSING_CONFIG, mel_filter_bank) )
        synthetic_lower_amplitude_log_mel = (
            extract_log_mel_spectrogram(synthetic_lower_amplitude, PREPROCESSING_CONFIG, mel_filter_bank) )
        synthetic_silence_log_mel = (
            extract_log_mel_spectrogram(synthetic_silence, PREPROCESSING_CONFIG, mel_filter_bank) )
        synthetic_noise_log_mel = (
            extract_log_mel_spectrogram(synthetic_noise, PREPROCESSING_CONFIG, mel_filter_bank) )
        synthetic_repeated_log_mel = (
            extract_log_mel_spectrogram(synthetic_low_frequency, PREPROCESSING_CONFIG, mel_filter_bank) )

        # Calculate the equivalent high-level Librosa result
        reference_mel_power = ( librosa.feature.melspectrogram( y=synthetic_noise, sr=FEATURE_SAMPLE_RATE,
                n_fft=FEATURE_N_FFT, hop_length=FEATURE_HOP_LENGTH, win_length=FEATURE_WIN_LENGTH,
                window=FEATURE_WINDOW, center=FEATURE_CENTER, pad_mode=FEATURE_PAD_MODE, power=FEATURE_POWER,
                n_mels=FEATURE_N_MELS, fmin=FEATURE_FMIN, fmax=FEATURE_FMAX, htk=FEATURE_HTK,
                norm=FEATURE_MEL_NORM, dtype=np.float32 ) )
        reference_log_mel = librosa.power_to_db( reference_mel_power, ref=FEATURE_DB_REF, amin=FEATURE_AMIN,
            top_db=FEATURE_TOP_DB )
        reference_log_mel = ( reference_log_mel[..., np.newaxis] )

    # Validate the intermediate STFT representation

    synthetic_stft = librosa.stft( synthetic_low_frequency, n_fft=FEATURE_N_FFT, hop_length=FEATURE_HOP_LENGTH,
        win_length=FEATURE_WIN_LENGTH, window=FEATURE_WINDOW, center=FEATURE_CENTER, pad_mode=FEATURE_PAD_MODE )

    # Evaluate frequency localization

    # Exclude boundary frames when identifying dominant bands.

    synthetic_low_dominant_band = int(np.argmax(synthetic_low_log_mel[:, 4:-4, 0].mean(axis=1)))

    synthetic_high_dominant_band = int(np.argmax(synthetic_high_log_mel[:, 4:-4, 0].mean(axis=1)))

    # Evaluate preservation of amplitude differences

    # Halving waveform amplitude reduces spectral power by a
    # factor of four, corresponding to approximately -6.02 dB.

    expected_amplitude_db_difference = ( 20 * np.log10(0.5) )

    observed_amplitude_db_difference = (
        float(synthetic_lower_amplitude_log_mel.max()) - float(synthetic_low_log_mel.max()) )

    # Evaluate numerical floor and reference agreement

    expected_silence_db = ( 10 * np.log10(FEATURE_AMIN / FEATURE_DB_REF) )

    maximum_reference_difference = float(np.max(np.abs(synthetic_noise_log_mel - reference_log_mel)))

    synthetic_feature_arrays = [ synthetic_low_log_mel, synthetic_high_log_mel, synthetic_lower_amplitude_log_mel,
        synthetic_silence_log_mel, synthetic_noise_log_mel ]

    # Verify invalid input rejection

    invalid_length_rejected = False

    try:
        extract_log_mel_spectrogram( np.zeros(SEGMENT_SAMPLES - 1, dtype=np.float32), PREPROCESSING_CONFIG,
            mel_filter_bank )

    except ValueError:
        invalid_length_rejected = True

    invalid_values_rejected = False

    synthetic_invalid_waveform = ( synthetic_low_frequency.copy() )

    synthetic_invalid_waveform[0] = np.nan

    try:
        extract_log_mel_spectrogram(synthetic_invalid_waveform, PREPROCESSING_CONFIG, mel_filter_bank)

    except ValueError:
        invalid_values_rejected = True

    # Consolidate synthetic validation checks

    synthetic_feature_checks = { "Correct STFT dimensions":
            synthetic_stft.shape == (FEATURE_N_FREQUENCY_BINS, FEATURE_N_FRAMES),
        "Correct individual feature dimensions":
            all((array.shape == FEATURE_INPUT_SHAPE for array in synthetic_feature_arrays)),
        "Correct numerical representation":
            all((array.dtype == np.float32 for array in synthetic_feature_arrays)),
        "All synthetic feature values are finite":
            all((np.isfinite(array).all() for array in synthetic_feature_arrays)),
        "Correct within-spectrogram dynamic range": all(
                np.ptp(array) <= FEATURE_TOP_DB + FEATURE_NUMERICAL_TOLERANCE
                for array in synthetic_feature_arrays ), "Consistent repeated feature extraction":
            np.allclose(synthetic_low_log_mel, synthetic_repeated_log_mel, rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE),
        "Correct frequency ordering": synthetic_low_dominant_band < synthetic_high_dominant_band,
        "Correct amplitude-related decibel difference": np.isclose( observed_amplitude_db_difference,
                expected_amplitude_db_difference, atol=FEATURE_NUMERICAL_TOLERANCE ),
        "Correct logarithmic floor for silent input":
            np.allclose(synthetic_silence_log_mel, expected_silence_db, rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE),
        "Agreement with high-level Librosa implementation":
            np.allclose(synthetic_noise_log_mel, reference_log_mel, rtol=1e-05, atol=FEATURE_NUMERICAL_TOLERANCE),
        "Invalid waveform length rejected": invalid_length_rejected, "Non-finite waveform rejected":
            invalid_values_rejected }

    synthetic_feature_validation_df = pd.DataFrame( synthetic_feature_checks.items(),
        columns=["Validation check", "Passed"] )

    display(synthetic_feature_validation_df)

    print(f'\nPassed synthetic checks: {sum(synthetic_feature_checks.values())}/{len(synthetic_feature_checks)}')

    print("\nSYNTHETIC FREQUENCY AND AMPLITUDE VALIDATION")

    print(f'440 Hz dominant Mel band: {synthetic_low_dominant_band}')

    print(f'4,000 Hz dominant Mel band: {synthetic_high_dominant_band}')

    print(f'Expected amplitude difference: {expected_amplitude_db_difference:.6f} dB')

    print(f'Observed amplitude difference: {observed_amplitude_db_difference:.6f} dB')

    print(f'Expected silence floor: {expected_silence_db:.6f} dB')

    print(f'Maximum difference from reference implementation: {maximum_reference_difference:.8f} dB')

    if not all(synthetic_feature_checks.values()):
        failed_synthetic_feature_checks = [name for name, passed in synthetic_feature_checks.items() if not passed]
        raise RuntimeError(f'Synthetic feature extraction validation failed: {failed_synthetic_feature_checks}')

    # Visualize the synthetic feature representations

    synthetic_plot_examples = [ ( "440 Hz sinusoidal signal", synthetic_low_log_mel ), (
            "4,000 Hz sinusoidal signal", synthetic_high_log_mel ), ( "440 Hz signal with half amplitude",
            synthetic_lower_amplitude_log_mel ), ( "Synthetic white noise", synthetic_noise_log_mel ) ]

    synthetic_vmax = max((float(array.max()) for _, array in synthetic_plot_examples))

    synthetic_vmin = min((float(array.min()) for _, array in synthetic_plot_examples))

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout='constrained')

    for ax, (plot_title, array) in zip(axes.flat, synthetic_plot_examples):
        image = librosa.display.specshow( array[:, :, 0], sr=FEATURE_SAMPLE_RATE, hop_length=FEATURE_HOP_LENGTH,
            x_axis="time", y_axis="mel", fmin=FEATURE_FMIN, fmax=FEATURE_FMAX, htk=FEATURE_HTK, cmap="magma",
            vmin=synthetic_vmin, vmax=synthetic_vmax, ax=ax )
        ax.set_title(plot_title)

    fig.colorbar(image, ax=axes.ravel().tolist(), label='Relative spectral power (dB)')

    fig.suptitle('Synthetic Log-Mel Spectrogram Validation', fontsize=15, fontweight='bold')

    save_current_figure()

    print("\nSynthetic feature extraction validated successfully.")

    # ---- Source notebook code cell 27 ----
    print("\n[Preprocessing stage 27]", flush=True)
    # 2.8.5. FEATURE EXTRACTION COMPUTATIONAL BENCHMARK

    print("FEATURE EXTRACTION COMPUTATIONAL BENCHMARK")

    FEATURE_BENCHMARK_SIZE = 100

    # Select benchmark-eligible audio segments

    benchmark_eligibility_mask = (
        feature_segment_metadata_df['benchmark_eligible'].astype(str).str.strip().str.lower().eq('true') )

    eligible_feature_benchmark_indices = (
        feature_segment_metadata_df.loc[benchmark_eligibility_mask, 'segment_index'].to_numpy(dtype=np.int64) )

    if len(eligible_feature_benchmark_indices) == 0:
        raise RuntimeError('No benchmark-eligible audio segments were found.')

    feature_benchmark_rng = np.random.default_rng(RANDOM_SEED)

    feature_benchmark_indices = np.sort( feature_benchmark_rng.choice( eligible_feature_benchmark_indices,
            size=min(FEATURE_BENCHMARK_SIZE, len(eligible_feature_benchmark_indices)), replace=False ) )

    # Warm up the feature extraction implementation

    with threadpool_limits(limits=FEATURE_BLAS_THREADS, user_api='blas'):
        _ = extract_log_mel_spectrogram( feature_segment_waveforms[feature_benchmark_indices[0]],
            PREPROCESSING_CONFIG, mel_filter_bank )

        # Measure sequential feature extraction performance
        feature_benchmark_start_time = perf_counter()
        for segment_index in feature_benchmark_indices:
            _ = extract_log_mel_spectrogram( feature_segment_waveforms[segment_index], PREPROCESSING_CONFIG,
                mel_filter_bank )
        feature_benchmark_elapsed = ( perf_counter() - feature_benchmark_start_time )

    # Estimate complete dataset extraction time

    feature_benchmark_rate = ( len(feature_benchmark_indices) / feature_benchmark_elapsed )

    estimated_complete_extraction_seconds = ( FEATURE_N_SEGMENTS / feature_benchmark_rate )

    feature_benchmark_summary_df = pd.DataFrame({ "Metric": [ "benchmark_eligible_segments",
            "benchmarked_segments", "benchmark_execution_seconds", "segments_per_second",
            "mean_seconds_per_segment", "estimated_complete_extraction_seconds",
            "estimated_complete_extraction_minutes", "blas_threads" ], "Value": [
            len(eligible_feature_benchmark_indices), len(feature_benchmark_indices), feature_benchmark_elapsed,
            feature_benchmark_rate, feature_benchmark_elapsed / len(feature_benchmark_indices),
            estimated_complete_extraction_seconds, estimated_complete_extraction_seconds / 60,
            FEATURE_BLAS_THREADS ] })

    display(feature_benchmark_summary_df)

    print(f'\nEstimated complete feature extraction time: {estimated_complete_extraction_seconds / 60:.2f} minutes')

    print('\nThis estimate excludes complete dataset validation, visualization and final serialization overhead.')

    print('Benchmark feature representations were not retained for predictive model development.')

    # ---- Source notebook code cell 28 ----
    print("\n[Preprocessing stage 28]", flush=True)
    # 2.8.6. COMPLETE DATASET LOG-MEL SPECTROGRAM EXTRACTION

    print("COMPLETE DATASET LOG-MEL SPECTROGRAM EXTRACTION")

    # Prepare the temporary memory-mapped feature array

    # Remove an incomplete temporary feature file from a
    # previous unsuccessful extraction attempt.

    if TEMP_FEATURES_PATH.exists():
        TEMP_FEATURES_PATH.unlink()

    feature_writer = open_memmap( TEMP_FEATURES_PATH, mode="w+", dtype=FEATURE_DTYPE,
        shape=EXPECTED_FEATURE_ARRAY_SHAPE )

    # Initialize feature extraction metadata

    feature_statistics_records = []

    feature_processing_errors = []

    successfully_extracted_features = 0

    complete_extraction_start_time = perf_counter()

    # Process all audio segments

    try:
        with threadpool_limits(limits=FEATURE_BLAS_THREADS, user_api='blas'):
            for segment_index in progress_bar( range(FEATURE_N_SEGMENTS), desc="Extracting Log-Mel spectrograms",
                unit="segment" ):
                segment_id = ( feature_segment_metadata_df.at[segment_index, 'segment_id'] )
                try:

                    # Retrieve the corresponding waveform.
                    waveform = feature_segment_waveforms[segment_index]

                    # Calculate the Log-Mel representation.
                    log_mel_feature = (
                        extract_log_mel_spectrogram(waveform, PREPROCESSING_CONFIG, mel_filter_bank) )

                    # Preserve the global segment index as the
                    # corresponding feature array index.
                    feature_writer[segment_index] = ( log_mel_feature )

                    # Calculate descriptive statistics without
                    # applying dataset-level normalization.
                    feature_minimum = float(log_mel_feature.min())
                    feature_maximum = float(log_mel_feature.max())
                    feature_mean = float(log_mel_feature.mean(dtype=np.float64))
                    feature_std = float(log_mel_feature.std(dtype=np.float64))
                    feature_dynamic_range = ( feature_maximum - feature_minimum )

                    # Retain traceability and numerical metadata.
                    feature_statistics_records.append({ "feature_index": segment_index, "segment_id": segment_id,
                        "feature_n_mels": log_mel_feature.shape[0], "feature_n_frames": log_mel_feature.shape[1],
                        "feature_n_channels": log_mel_feature.shape[2], "feature_dtype":
                            str(log_mel_feature.dtype), "feature_min_db": feature_minimum, "feature_max_db":
                            feature_maximum, "feature_mean_db": feature_mean, "feature_std_db": feature_std,
                        "feature_dynamic_range_db": feature_dynamic_range, "feature_all_finite":
                            bool(np.isfinite(log_mel_feature).all()), "feature_constant":
                            feature_dynamic_range <= FEATURE_NUMERICAL_TOLERANCE, "feature_extraction_success":
                            True })
                    successfully_extracted_features += 1
                except Exception as error:
                    feature_processing_errors.append({ "segment_index": segment_index, "segment_id": segment_id,
                        "error_type": type(error).__name__, "error_message": str(error) })

                    # Stop immediately instead of silently
                    # changing the predefined dataset composition.
                    raise RuntimeError(f'Feature extraction failed for {segment_id}: {error}') from error

    finally:

        # Flush written data and release the memory mapping.
        feature_writer.flush()
        del feature_writer

    complete_extraction_elapsed = ( perf_counter() - complete_extraction_start_time )

    # Construct the feature extraction metadata manifest

    feature_statistics_df = pd.DataFrame(feature_statistics_records)

    if len(feature_statistics_df) != FEATURE_N_SEGMENTS:
        raise RuntimeError('Incomplete feature extraction metadata.')

    # Merge with the authoritative segment metadata.

    feature_extraction_metadata_df = (
        feature_segment_metadata_df.merge(feature_statistics_df, on='segment_id', how='left', validate='one_to_one')
        .sort_values("feature_index") .reset_index(drop=True) )

    # Display extraction results

    print("\nFEATURE EXTRACTION EXECUTION SUMMARY")

    print(f'Expected feature representations: {FEATURE_N_SEGMENTS:,}')

    print(f'Successfully extracted features: {successfully_extracted_features:,}')

    print(f'Feature extraction errors: {len(feature_processing_errors)}')

    print(f'Extraction execution time: {complete_extraction_elapsed:.2f} seconds')

    print(f'Extraction throughput: {FEATURE_N_SEGMENTS / complete_extraction_elapsed:.2f} segments/second')

    print("\nFEATURE EXTRACTION METADATA PREVIEW")

    feature_preview_columns = [ "feature_index", "segment_id", "genre", "feature_n_mels", "feature_n_frames",
        "feature_n_channels", "feature_min_db", "feature_max_db", "feature_mean_db", "feature_std_db",
        "feature_dynamic_range_db" ]

    display(feature_extraction_metadata_df[feature_preview_columns].head(12))

    print('\nComplete feature extraction finished.')

    # ---- Source notebook code cell 29 ----
    print("\n[Preprocessing stage 29]", flush=True)
    # 2.8.7. LOG-MEL FEATURE DESCRIPTIVE STATISTICS

    print("LOG-MEL FEATURE DESCRIPTIVE STATISTICS")

    # Calculate feature-level descriptive statistics

    feature_statistical_columns = [ "feature_min_db", "feature_max_db", "feature_mean_db", "feature_std_db",
        "feature_dynamic_range_db" ]

    feature_descriptive_statistics_df = ( feature_extraction_metadata_df[feature_statistical_columns].describe().T
    )

    print("\nCOMPLETE DATASET FEATURE STATISTICS")

    display(feature_descriptive_statistics_df)

    # Summarize numerical feature characteristics

    global_feature_minimum = float(feature_extraction_metadata_df['feature_min_db'].min())

    global_feature_maximum = float(feature_extraction_metadata_df['feature_max_db'].max())

    maximum_feature_dynamic_range = float(feature_extraction_metadata_df['feature_dynamic_range_db'].max())

    constant_feature_count = int(feature_extraction_metadata_df['feature_constant'].sum())

    nonfinite_feature_count = int((~feature_extraction_metadata_df['feature_all_finite']).sum())

    print("\nNUMERICAL FEATURE SUMMARY")

    print(f'Global minimum feature value: {global_feature_minimum:.6f} dB')

    print(f'Global maximum feature value: {global_feature_maximum:.6f} dB')

    print(f'Maximum individual dynamic range: {maximum_feature_dynamic_range:.6f} dB')

    print(f'Constant spectrograms: {constant_feature_count}')

    print(f'Spectrograms containing non-finite values: {nonfinite_feature_count}')

    # Summarize feature extraction by musical genre

    genre_feature_summary_df = ( feature_extraction_metadata_df.groupby('genre').agg(
            recordings=("recording_id", "nunique"), segments=("segment_id", "count"),
            acoustic_groups=("acoustic_group_id", "nunique"), minimum_db=("feature_min_db", "min"),
            maximum_db=("feature_max_db", "max"), mean_segment_db=("feature_mean_db", "mean"),
            median_segment_db=("feature_mean_db", "median"), mean_segment_std_db=("feature_std_db", "mean"),
            mean_dynamic_range_db=( "feature_dynamic_range_db", "mean" ), constant_spectrograms=(
                "feature_constant", "sum" ), finite_spectrograms=( "feature_all_finite", "sum" ) )
        .reindex(GENRE_CLASSES) )

    print("\nGENRE-LEVEL FEATURE EXTRACTION SUMMARY")

    display(genre_feature_summary_df)

    # Select the benchmark-eligible subset for new visual
    # characterization of the extracted feature distributions

    feature_visualization_df = ( feature_extraction_metadata_df.loc[
            feature_extraction_metadata_df['benchmark_eligible'].astype(str).str.strip().str.lower().eq('true')
        ].copy() )

    print(f'\nBenchmark-eligible segments used for qualitative visualization: {len(feature_visualization_df):,}')

    # Visualize feature-level descriptive distributions

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    sns.histplot(data=feature_visualization_df, x='feature_mean_db', bins=40, color='steelblue', ax=axes[0])

    axes[0].set_title('Mean Log-Mel Feature Values')

    axes[0].set_xlabel('Mean segment spectral power (dB)')

    axes[0].set_ylabel("Number of segments")

    sns.histplot(data=feature_visualization_df, x='feature_std_db', bins=40, color='darkorange', ax=axes[1])

    axes[1].set_title('Within-Spectrogram Standard Deviations')

    axes[1].set_xlabel('Within-spectrogram standard deviation (dB)')

    axes[1].set_ylabel("Number of segments")

    fig.suptitle('Log-Mel Feature Distributions — Benchmark Subset', fontsize=15, fontweight='bold')

    plt.tight_layout()

    save_current_figure()

    # Visualize genre-level mean feature distributions

    plt.figure(figsize=(14, 6))

    sns.boxplot( data=feature_visualization_df, x="genre", y="feature_mean_db", order=GENRE_CLASSES,
        color="steelblue", showfliers=True, flierprops={'markersize': 3, 'alpha': 0.4} )

    plt.title( "Mean Log-Mel Feature Values by Musical Genre\n" "Benchmark-Eligible Subset", fontsize=14,
        fontweight="bold" )

    plt.xlabel("Musical genre")

    plt.ylabel("Mean segment spectral power (dB)")

    plt.xticks(rotation=45)

    plt.tight_layout()

    save_current_figure()

    print( "\nThe descriptive statistics calculated in this section "
        "are not used as feature normalization parameters." )

    # ---- Source notebook code cell 30 ----
    print("\n[Preprocessing stage 30]", flush=True)
    # 2.8.8. REPRESENTATIVE LOG-MEL SPECTROGRAM VISUALIZATION

    print("REPRESENTATIVE LOG-MEL SPECTROGRAM VISUALIZATION")

    # Load the temporary extracted feature collection

    visualization_feature_array = np.load(TEMP_FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    # Select one deterministic representative per genre

    # Use the first benchmark-eligible recording in each genre
    # and its first temporal segment.

    representative_feature_metadata_df = (
        feature_visualization_df.loc[feature_visualization_df['segment_index_within_recording'].eq(0)].sort_values(
            ["genre", "recording_id", "feature_index"] ) .groupby( "genre", sort=False ) .head(1)
        .set_index("genre") .reindex(GENRE_CLASSES) .reset_index() )

    if ( len(representative_feature_metadata_df) != len(GENRE_CLASSES)
        or representative_feature_metadata_df['feature_index'].isna().any() ):
        raise RuntimeError('A benchmark-eligible representative could not be selected for every musical genre.')

    # Recover the representative feature representations

    representative_log_mel_features = []

    for row in representative_feature_metadata_df.itertuples(index=False):
        feature_index = int(row.feature_index)
        representative_log_mel_features.append(
            np.array(visualization_feature_array[feature_index, :, :, 0], copy=True) )

    # Define a common visualization color scale

    representative_vmin = min((float(array.min()) for array in representative_log_mel_features))

    representative_vmax = max((float(array.max()) for array in representative_log_mel_features))

    print(f'\nShared visualization minimum: {representative_vmin:.4f} dB')

    print(f'Shared visualization maximum: {representative_vmax:.4f} dB')

    print("\nSELECTED REPRESENTATIVE SEGMENTS")

    display( representative_feature_metadata_df[ [ "genre", "recording_id", "segment_id", "feature_index",
                "feature_min_db", "feature_max_db", "feature_mean_db" ] ] )

    # Visualize one Log-Mel spectrogram per musical genre

    fig, axes = plt.subplots(5, 2, figsize=(15, 19), layout='constrained')

    for ax, row, log_mel_feature in zip( axes.flat, representative_feature_metadata_df.itertuples(index=False),
        representative_log_mel_features ):
        image = librosa.display.specshow( log_mel_feature, sr=FEATURE_SAMPLE_RATE, hop_length=FEATURE_HOP_LENGTH,
            x_axis="time", y_axis="mel", fmin=FEATURE_FMIN, fmax=FEATURE_FMAX, htk=FEATURE_HTK, cmap="magma",
            vmin=representative_vmin, vmax=representative_vmax, ax=ax )
        ax.set_title( f"{row.genre.capitalize()} — " f"{Path(row.recording_id).name}\n"
            f"Segment {row.segment_index_within_recording:02d}", fontsize=11, fontweight="bold" )
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlim(0, PREPROCESSING_CONFIG['segment_duration'])

    fig.colorbar(image, ax=axes.ravel().tolist(), label='Relative spectral power (dB)', shrink=0.8)

    fig.suptitle( "Representative Log-Mel Spectrograms by Musical Genre\n"
        "Shared Decibel Scale — Benchmark-Eligible Recordings", fontsize=16, fontweight="bold" )

    save_current_figure()

    # Release the temporary visualization memory mapping.

    del visualization_feature_array

    print('\nRepresentative Log-Mel spectrogram visualization completed successfully.')

    # ---- Source notebook code cell 31 ----
    print("\n[Preprocessing stage 31]", flush=True)
    # 2.8.9. STORED FEATURE INTEGRITY VALIDATION

    print("STORED LOG-MEL FEATURE INTEGRITY VALIDATION")

    feature_integrity_start_time = perf_counter()

    # Reload the temporary memory-mapped feature array

    feature_validation_array = np.load(TEMP_FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    if feature_validation_array.shape != EXPECTED_FEATURE_ARRAY_SHAPE:
        raise RuntimeError('Unexpected stored feature array dimensions.')

    # Initialize bounded-memory validation counters

    inspected_feature_count = 0

    finite_feature_count = 0

    nan_feature_value_count = 0

    positive_inf_feature_value_count = 0

    negative_inf_feature_value_count = 0

    constant_stored_feature_count = 0

    invalid_dynamic_range_count = 0

    invalid_floor_feature_count = 0

    stored_statistics_mismatch_count = 0

    stored_feature_minimum = np.inf

    stored_feature_maximum = -np.inf

    minimum_allowed_db = ( 10 * np.log10(FEATURE_AMIN / FEATURE_DB_REF) )

    # Inspect all stored feature representations

    for batch_start in progress_bar( range(0, FEATURE_N_SEGMENTS, FEATURE_VALIDATION_BATCH_SIZE),
        desc="Validating stored spectrograms", unit="batch" ):
        batch_end = min(batch_start + FEATURE_VALIDATION_BATCH_SIZE, FEATURE_N_SEGMENTS)
        feature_batch = feature_validation_array[batch_start:batch_end]
        batch_size = len(feature_batch)
        flattened_feature_batch = feature_batch.reshape(batch_size, -1)

        # Check every stored numerical value.
        batch_finite_mask = np.isfinite(flattened_feature_batch).all(axis=1)
        finite_feature_count += int(batch_finite_mask.sum())
        nan_feature_value_count += int(np.isnan(flattened_feature_batch).sum())
        positive_inf_feature_value_count += int(np.isposinf(flattened_feature_batch).sum())
        negative_inf_feature_value_count += int(np.isneginf(flattened_feature_batch).sum())

        # Calculate per-spectrogram numerical properties.
        batch_minimums = flattened_feature_batch.min(axis=1)
        batch_maximums = flattened_feature_batch.max(axis=1)
        batch_means = flattened_feature_batch.mean(axis=1, dtype=np.float64)
        batch_stds = flattened_feature_batch.std(axis=1, dtype=np.float64)
        batch_dynamic_ranges = ( batch_maximums.astype(np.float64) - batch_minimums.astype(np.float64) )
        constant_stored_feature_count += int((batch_dynamic_ranges <= FEATURE_NUMERICAL_TOLERANCE).sum())
        invalid_dynamic_range_count += int(
            (batch_dynamic_ranges > FEATURE_TOP_DB + FEATURE_NUMERICAL_TOLERANCE).sum() )
        invalid_floor_feature_count += int(
            (batch_minimums < minimum_allowed_db - FEATURE_NUMERICAL_TOLERANCE).sum() )
        stored_feature_minimum = min(stored_feature_minimum, float(batch_minimums.min()))
        stored_feature_maximum = max(stored_feature_maximum, float(batch_maximums.max()))

        # Compare stored numerical values with the statistics
        # recorded during feature extraction.
        batch_metadata = ( feature_extraction_metadata_df.iloc[batch_start:batch_end] )
        statistics_match = (
            np.isclose(batch_minimums, batch_metadata['feature_min_db'], rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE)
            & np.isclose(batch_maximums, batch_metadata['feature_max_db'], rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE)
            & np.isclose(batch_means, batch_metadata['feature_mean_db'], rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE)
            & np.isclose(batch_stds, batch_metadata['feature_std_db'], rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE) )
        stored_statistics_mismatch_count += int((~statistics_match).sum())
        inspected_feature_count += batch_size

    # Validate deterministic feature reconstruction

    feature_reconstruction_indices = np.unique(np.linspace(0, FEATURE_N_SEGMENTS - 1, num=20, dtype=np.int64))

    feature_reconstruction_results = []

    with threadpool_limits(limits=FEATURE_BLAS_THREADS, user_api='blas'):
        for feature_index in feature_reconstruction_indices:
            recalculated_feature = ( extract_log_mel_spectrogram( feature_segment_waveforms[feature_index],
                    PREPROCESSING_CONFIG, mel_filter_bank ) )
            stored_feature = feature_validation_array[feature_index]
            reconstruction_maximum_error = float(np.max(np.abs(recalculated_feature - stored_feature)))
            feature_reconstruction_results.append({ "feature_index": int(feature_index), "segment_id":
                    feature_extraction_metadata_df.at[feature_index, 'segment_id'],
                "maximum_absolute_difference_db": reconstruction_maximum_error, "reconstruction_valid": bool(
                        np.allclose(recalculated_feature, stored_feature, rtol=0, atol=FEATURE_NUMERICAL_TOLERANCE)
                    ) })

    feature_reconstruction_validation_df = pd.DataFrame(feature_reconstruction_results)

    # Summarize stored feature integrity

    feature_integrity_elapsed = ( perf_counter() - feature_integrity_start_time )

    print("\nSTORED FEATURE INTEGRITY SUMMARY")

    print(f'Inspected spectrograms: {inspected_feature_count:,}')

    print(f'Finite spectrograms: {finite_feature_count:,}')

    print(f'NaN feature values: {nan_feature_value_count:,}')

    print(f'Positive infinite feature values: {positive_inf_feature_value_count:,}')

    print(f'Negative infinite feature values: {negative_inf_feature_value_count:,}')

    print(f'Constant spectrograms: {constant_stored_feature_count}')

    print(f'Invalid dynamic ranges: {invalid_dynamic_range_count}')

    print(f'Invalid numerical floors: {invalid_floor_feature_count}')

    print(f'Stored statistics mismatches: {stored_statistics_mismatch_count}')

    print(f'Stored global minimum: {stored_feature_minimum:.6f} dB')

    print(f'Stored global maximum: {stored_feature_maximum:.6f} dB')

    print(f'Integrity validation time: {feature_integrity_elapsed:.2f} seconds')

    print("\nDETERMINISTIC FEATURE RECONSTRUCTION VALIDATION")

    display(feature_reconstruction_validation_df)

    print( f"\nReconstruction checks passed: "
        f"{feature_reconstruction_validation_df['reconstruction_valid'].sum()}/"
        f"{len(feature_reconstruction_validation_df)}" )

    # ---- Source notebook code cell 32 ----
    print("\n[Preprocessing stage 32]", flush=True)
    # 2.8.10. EXPERIMENTAL METADATA AND CONSOLIDATED FEATURE VALIDATION

    print("EXPERIMENTAL METADATA PRESERVATION")

    # Compare original and feature-level metadata

    original_feature_reference_df = (
        feature_segment_metadata_df.sort_values('segment_index').reset_index(drop=True) )

    generated_feature_reference_df = (
        feature_extraction_metadata_df.sort_values('feature_index').reset_index(drop=True) )

    feature_metadata_preservation_results = []

    for column in original_feature_reference_df.columns:
        metadata_preserved = (
            original_feature_reference_df[column].equals(generated_feature_reference_df[column]) )
        feature_metadata_preservation_results.append({'Metadata column': column, 'Preserved': metadata_preserved})

    feature_metadata_preservation_df = pd.DataFrame(feature_metadata_preservation_results)

    print("\nEXPERIMENTAL METADATA PRESERVATION")

    display( feature_metadata_preservation_df.loc[
            feature_metadata_preservation_df['Metadata column'].isin(feature_required_metadata_columns) ] )

    all_feature_metadata_preserved = bool(feature_metadata_preservation_df['Preserved'].all())

    # Validate recording-level and acoustic group-level
    # experimental separation

    feature_partition_validation_records = []

    for partition_column in feature_partition_columns:
        partition_values_valid = (
            feature_extraction_metadata_df[partition_column].isin(['train', 'validation', 'test']).all() )
        recording_partition_counts = (
            feature_extraction_metadata_df.groupby('recording_id')[partition_column].nunique() )
        group_partition_counts = (
            feature_extraction_metadata_df.groupby('acoustic_group_id')[partition_column].nunique() )
        original_partition_counts = ( feature_segment_metadata_df[partition_column].value_counts() )
        generated_partition_counts = ( feature_extraction_metadata_df[partition_column].value_counts() )
        partition_checks = { "Valid partition labels": partition_values_valid,
            "Recording-level separation preserved": recording_partition_counts.eq(1).all(),
            "Acoustic group-level separation preserved": group_partition_counts.eq(1).all(),
            "Original partition assignments preserved": original_feature_reference_df[partition_column].equals(
                    generated_feature_reference_df[partition_column] ), "Original partition counts preserved":
                original_partition_counts.sort_index().equals(generated_partition_counts.sort_index()) }
        feature_partition_validation_records.append({ "Experimental partition": partition_column,
            "Train features": int(generated_partition_counts.get("train", 0)), "Validation features":
                int(generated_partition_counts.get('validation', 0)), "Test features":
                int(generated_partition_counts.get("test", 0)), "Passed checks": sum(partition_checks.values()),
            "Total checks": len(partition_checks), "All checks passed": all(partition_checks.values()) })

    feature_partition_validation_df = pd.DataFrame(feature_partition_validation_records)

    print("\nEXPERIMENTAL PARTITION VALIDATION")

    display(feature_partition_validation_df)

    print( f"\nPassed experimental partition checks: "
        f"{feature_partition_validation_df['Passed checks'].sum()}/"
        f"{feature_partition_validation_df['Total checks'].sum()}" )

    # Consolidate all feature extraction validation checks

    consolidated_feature_checks = { "All feature input validation checks passed":
            all(feature_input_checks.values()), "All Mel filter bank validation checks passed":
            all(mel_filter_checks.values()), "All synthetic feature extraction checks passed":
            all(synthetic_feature_checks.values()), "Expected number of extracted spectrograms":
            successfully_extracted_features == FEATURE_N_SEGMENTS, "No unexpected feature extraction errors":
            len(feature_processing_errors) == 0, "Expected feature metadata observations":
            len(feature_extraction_metadata_df) == FEATURE_N_SEGMENTS, "Unique feature indices":
            feature_extraction_metadata_df['feature_index'].is_unique, "Continuous feature indices":
            np.array_equal( feature_extraction_metadata_df['feature_index'].to_numpy(),
                np.arange(FEATURE_N_SEGMENTS) ), "Unique segment identifiers":
            feature_extraction_metadata_df['segment_id'].is_unique,
        "Correct feature-to-segment index correspondence": np.array_equal(
                feature_extraction_metadata_df['feature_index'].to_numpy(),
                feature_extraction_metadata_df['segment_index'].to_numpy() ),
        "Correct stored feature array dimensions": feature_validation_array.shape == EXPECTED_FEATURE_ARRAY_SHAPE,
        "Correct stored feature numerical representation": feature_validation_array.dtype == FEATURE_DTYPE,
        "Correct total number of feature values": feature_validation_array.size == expected_feature_values,
        "Correct number of Mel frequency bands":
            feature_extraction_metadata_df['feature_n_mels'].eq(FEATURE_N_MELS).all(),
        "Correct number of temporal frames":
            feature_extraction_metadata_df['feature_n_frames'].eq(FEATURE_N_FRAMES).all(),
        "Correct number of feature channels":
            feature_extraction_metadata_df['feature_n_channels'].eq(FEATURE_CHANNELS).all(),
        "All stored spectrograms inspected": inspected_feature_count == FEATURE_N_SEGMENTS,
        "All stored spectrograms contain finite values": finite_feature_count == FEATURE_N_SEGMENTS,
        "No NaN feature values": nan_feature_value_count == 0, "No positive infinite feature values":
            positive_inf_feature_value_count == 0, "No negative infinite feature values":
            negative_inf_feature_value_count == 0, "No constant stored spectrograms":
            constant_stored_feature_count == 0, "Valid within-spectrogram dynamic ranges":
            invalid_dynamic_range_count == 0, "Valid logarithmic numerical floors":
            invalid_floor_feature_count == 0, "Stored feature statistics match extraction metadata":
            stored_statistics_mismatch_count == 0, "All deterministic feature reconstruction checks passed":
            feature_reconstruction_validation_df['reconstruction_valid'].all(),
        "All feature extraction metadata report success":
            feature_extraction_metadata_df['feature_extraction_success'].all(),
        "All expected musical genres preserved":
            feature_extraction_metadata_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'],
        "All retained recordings preserved":
            feature_extraction_metadata_df['recording_id'].nunique() == FEATURE_N_RECORDINGS,
        "All acoustic groups preserved": feature_extraction_metadata_df['acoustic_group_id'].nunique()
            == feature_segment_metadata_df['acoustic_group_id'].nunique(),
        "Original genre-level segment counts preserved":
            feature_segment_metadata_df['genre'].value_counts().sort_index().equals(
                feature_extraction_metadata_df['genre'].value_counts().sort_index() ),
        "All original segment metadata preserved": all_feature_metadata_preserved,
        "All experimental partition checks passed": feature_partition_validation_df['All checks passed'].all(),
        "No spectrogram resizing configured": PREPROCESSING_CONFIG['spectrogram_resize'] is None,
        "Features stored before dataset-level normalization": PREPROCESSING_CONFIG['store_before_zscore'] is True,
        "No data augmentation configured": PREPROCESSING_CONFIG['data_augmentation'] is False }

    consolidated_feature_validation_df = pd.DataFrame( consolidated_feature_checks.items(),
        columns=["Validation check", "Passed"] )

    print("\n" + "=" * 75)

    print("CONSOLIDATED FEATURE EXTRACTION VALIDATION")

    display(consolidated_feature_validation_df)

    print( f"\nPassed consolidated checks: " f"{sum(consolidated_feature_checks.values())}/"
        f"{len(consolidated_feature_checks)}" )

    if not all(consolidated_feature_checks.values()):
        failed_consolidated_feature_checks = [ name for name, passed in consolidated_feature_checks.items()
            if not passed ]
        raise RuntimeError(f'Consolidated feature validation failed: {failed_consolidated_feature_checks}')

    print('\nAll consolidated feature extraction validation checks passed.')

    # ---- Source notebook code cell 33 ----
    print("\n[Preprocessing stage 33]", flush=True)
    # 2.8.11. FEATURE SERIALIZATION AND FINAL EXTRACTION SUMMARY

    print("FEATURE SERIALIZATION")

    # Confirm that consolidated validation was successful

    if not all(consolidated_feature_checks.values()):
        raise RuntimeError('Feature serialization is not permitted because consolidated validation failed.')

    # Validate the complete temporary array before publishing it.
    # This also permits recovery after a failed os.replace call, without
    # repeating feature extraction or the preceding integrity checks.
    import gc
    import os
    import time

    if not TEMP_FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Validated temporary feature file not found: {TEMP_FEATURES_PATH}")

    if (successfully_extracted_features != FEATURE_N_SEGMENTS
            or inspected_feature_count != FEATURE_N_SEGMENTS
            or len(feature_processing_errors) != 0
            or len(feature_extraction_metadata_df) != FEATURE_N_SEGMENTS):
        raise RuntimeError("Incomplete feature extraction or validation prevents serialization.")


    def verify_temporary_feature_file():
        """Check the NPY header and payload size without retaining a mapping."""
        array = np.load(TEMP_FEATURES_PATH, mmap_mode="r", allow_pickle=False)
        try:
            if (array.shape != EXPECTED_FEATURE_ARRAY_SHAPE
                    or array.dtype != FEATURE_DTYPE
                    or array.size != expected_feature_values):
                raise RuntimeError("Unexpected temporary feature dimensions or dtype.")
            if TEMP_FEATURES_PATH.stat().st_size != array.offset + array.nbytes:
                raise RuntimeError("Unexpected temporary feature file size.")
        finally:
            # This local mapping has no exported views.
            array._mmap.close()


    verify_temporary_feature_file()


    def release_feature_mappings(paths):
        """Release notebook bindings to obsolete feature arrays and their views."""
        targets = {os.path.normcase(os.path.abspath(os.fspath(p))) for p in paths}

        def references_target(value):
            while isinstance(value, np.ndarray):
                if isinstance(value, np.memmap):
                    filename = getattr(value, "filename", None)
                    if filename is not None:
                        if os.path.normcase(os.path.abspath(os.fspath(filename))) in targets:
                            return True
                value = value.base
            return False

        namespace = globals()
        released = []
        for name in list(namespace):
            if references_target(namespace.get(name)):
                namespace.pop(name, None)
                released.append(name)

        # IPython may retain arrays in its output cache after a variable is deleted.
        output_cache = namespace.get("Out")
        if isinstance(output_cache, dict):
            for key in list(output_cache):
                if references_target(output_cache.get(key)):
                    output_cache.pop(key, None)
                    released.append(f"Out[{key}]")

        # Do not forcibly close mappings that may still have live array views.
        gc.collect()
        return released


    released_feature_bindings = release_feature_mappings(
        [TEMP_FEATURES_PATH, FEATURES_PATH]
    )
    print(f"Released obsolete feature array bindings: {len(released_feature_bindings)}")

    # Serialize the feature extraction metadata

    feature_extraction_metadata_df.to_csv(TEMP_FEATURE_METADATA_PATH, index=False)

    # Reload the serialized metadata before publishing it.

    serialized_feature_metadata_df = pd.read_csv(TEMP_FEATURE_METADATA_PATH)

    # Validate serialized feature metadata

    serialized_feature_metadata_valid = True

    try:
        pd.testing.assert_frame_equal( feature_extraction_metadata_df.reset_index(drop=True),
            serialized_feature_metadata_df.reset_index(drop=True), check_dtype=False, check_exact=False,
            rtol=1e-7, atol=1e-7 )

    except AssertionError as error:
        serialized_feature_metadata_valid = False
        print(error)

    if not serialized_feature_metadata_valid:
        raise RuntimeError('Serialized feature metadata validation failed.')

    # Publish the validated feature files

    # Publish the validated features. Retry briefly in case the operating
    # system has not yet released a file handle.
    for attempt in range(3):
        try:
            os.replace(TEMP_FEATURES_PATH, FEATURES_PATH)
            break
        except PermissionError as exc:
            gc.collect()
            if attempt == 2:
                raise PermissionError(
                    "Cannot publish the validated feature file. Close other kernels "
                    "or processes using either feature file, then rerun prepare_data.py. "
                    "The validated temporary feature file has been preserved."
                ) from exc
            time.sleep(0.25)

    os.replace(TEMP_FEATURE_METADATA_PATH, FEATURE_METADATA_PATH)

    # Reload the final feature collection

    log_mel_features = np.load(FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    final_feature_array_valid = ( log_mel_features.shape == EXPECTED_FEATURE_ARRAY_SHAPE
        and log_mel_features.dtype == FEATURE_DTYPE and log_mel_features.size == expected_feature_values
        and not log_mel_features.flags.writeable )

    if not final_feature_array_valid:
        raise RuntimeError('Final serialized feature array validation failed.')

    # Calculate final storage and execution metrics

    final_feature_file_storage_mib = ( FEATURES_PATH.stat().st_size / 1024 ** 2 )

    final_feature_metadata_storage_mib = ( FEATURE_METADATA_PATH.stat().st_size / 1024 ** 2 )

    total_feature_extraction_elapsed = ( perf_counter() - feature_extraction_start_time )

    # Construct the final feature extraction summary

    feature_extraction_summary = { "input_recordings": int(FEATURE_N_RECORDINGS), "input_segments":
            int(FEATURE_N_SEGMENTS), "retained_genres": int(feature_extraction_metadata_df['genre'].nunique()),
        "retained_acoustic_groups": int(feature_extraction_metadata_df['acoustic_group_id'].nunique()),
        "successfully_extracted_features": int(successfully_extracted_features), "feature_extraction_errors":
            len(feature_processing_errors), "sample_rate": int(FEATURE_SAMPLE_RATE), "segment_samples":
            int(SEGMENT_SAMPLES), "n_fft": int(FEATURE_N_FFT), "hop_length": int(FEATURE_HOP_LENGTH),
        "linear_frequency_bins": int(FEATURE_N_FREQUENCY_BINS), "mel_frequency_bands": int(FEATURE_N_MELS),
        "temporal_frames": int(FEATURE_N_FRAMES), "feature_channels": int(FEATURE_CHANNELS),
        "individual_feature_shape": list(FEATURE_INPUT_SHAPE), "feature_array_shape":
            list(log_mel_features.shape), "feature_dtype": str(log_mel_features.dtype), "total_feature_values":
            int(log_mel_features.size), "global_minimum_db": float(stored_feature_minimum), "global_maximum_db":
            float(stored_feature_maximum), "maximum_individual_dynamic_range_db":
            float(maximum_feature_dynamic_range), "finite_spectrograms": int(finite_feature_count),
        "nan_feature_values": int(nan_feature_value_count), "positive_infinite_feature_values":
            int(positive_inf_feature_value_count), "negative_infinite_feature_values":
            int(negative_inf_feature_value_count), "constant_spectrograms": int(constant_stored_feature_count),
        "invalid_dynamic_ranges": int(invalid_dynamic_range_count), "invalid_numerical_floors":
            int(invalid_floor_feature_count), "stored_statistics_mismatches":
            int(stored_statistics_mismatch_count), "feature_array_storage_mib":
            float(final_feature_file_storage_mib), "feature_metadata_storage_mib":
            float(final_feature_metadata_storage_mib), "dataset_level_normalization_applied": False,
        "spectrogram_resizing_applied": False, "data_augmentation_applied": False,
        "original_segment_metadata_preserved": bool(all_feature_metadata_preserved), "input_checks_passed":
            int(sum(feature_input_checks.values())), "input_checks_total": len(feature_input_checks),
        "mel_filter_checks_passed": int(sum(mel_filter_checks.values())), "mel_filter_checks_total":
            len(mel_filter_checks), "synthetic_checks_passed": int(sum(synthetic_feature_checks.values())),
        "synthetic_checks_total": len(synthetic_feature_checks), "experimental_partition_checks_passed":
            int(feature_partition_validation_df['Passed checks'].sum()), "experimental_partition_checks_total":
            int(feature_partition_validation_df['Total checks'].sum()), "feature_reconstruction_checks_passed":
            int(feature_reconstruction_validation_df['reconstruction_valid'].sum()),
        "feature_reconstruction_checks_total": len(feature_reconstruction_validation_df),
        "consolidated_checks_passed": int(sum(consolidated_feature_checks.values())), "consolidated_checks_total":
            len(consolidated_feature_checks), "serialized_feature_metadata_valid":
            bool(serialized_feature_metadata_valid), "final_feature_array_valid": bool(final_feature_array_valid),
        "benchmark_segments_per_second": float(feature_benchmark_rate), "estimated_extraction_seconds":
            float(estimated_complete_extraction_seconds), "actual_extraction_seconds":
            float(complete_extraction_elapsed), "feature_integrity_validation_seconds":
            float(feature_integrity_elapsed), "total_elapsed_seconds": float(total_feature_extraction_elapsed) }

    # Save the feature extraction summary

    with open(FEATURE_SUMMARY_PATH, 'w', encoding='utf-8') as summary_file:
        json.dump(feature_extraction_summary, summary_file, indent=4, allow_nan=False)

    # Display the final summary

    final_feature_summary_df = pd.DataFrame(feature_extraction_summary.items(), columns=['Metric', 'Value'])

    print("\n" + "=" * 75)

    print("FINAL LOG-MEL FEATURE EXTRACTION SUMMARY")

    display(final_feature_summary_df)

    print("\nOUTPUT FILES")

    print(f'Log-Mel feature collection: {FEATURES_PATH}')

    print(f'Feature extraction metadata: {FEATURE_METADATA_PATH}')

    print(f'Feature extraction summary: {FEATURE_SUMMARY_PATH}')

    print(f'\nFinal feature array shape: {log_mel_features.shape}')

    print(f'Final feature array dtype: {log_mel_features.dtype}')

    print(f'Feature array storage: {final_feature_file_storage_mib:.3f} MiB')

    print(f'Total elapsed time: {total_feature_extraction_elapsed:.2f} seconds')

    print("\nNo original audio files were modified or deleted.")

    print("No standardized waveform files were duplicated.")

    print("No original segment metadata files were modified.")

    print("No experimental partition assignments were modified.")

    print("No dataset-level feature normalization was applied.")

    print("No spectrogram resizing was applied.")

    print("No data augmentation was applied.")

    print('\nLog-Mel spectrogram extraction completed successfully.')

    # ---- Source notebook code cell 36 ----
    print("\n[Preprocessing stage 36]", flush=True)
    from src.normalization import (validate_normalization_indices, combine_population_statistics, fit_global_zscore, apply_global_zscore, get_experimental_feature_indices, fit_experimental_normalization)

    # 2.9. FEATURE NORMALIZATION STRATEGY

    # 2.9.1. Normalization configuration and input preparation

    normalization_section_start = perf_counter()

    print("FEATURE NORMALIZATION STRATEGY")

    # Define the normalization configuration.
    NORMALIZATION_CONFIG = { "method": "global_zscore", "fit_scope": "training_only",
        "statistics_dtype": "float64", "output_dtype": "float32", "variance_ddof": 0,
        "epsilon": float(PREPROCESSING_CONFIG['normalization_epsilon']), "batch_size": 64,
        "minimum_standard_deviation": 1e-8, "preserve_original_features": True,
        "fit_protocol_parameters_during_preprocessing": False, "store_normalized_dataset": False }

    NORMALIZATION_BATCH_SIZE = NORMALIZATION_CONFIG["batch_size"]
    NORMALIZATION_EPSILON = NORMALIZATION_CONFIG["epsilon"]

    FEATURE_EXTRACTION_METADATA_PATH = ( PROCESSED_DIR / "feature_extraction_metadata.csv" )

    NORMALIZATION_SUMMARY_PATH = ( PROCESSED_DIR / "normalization_strategy_summary.json" )

    # Load the original feature collection without modifying it.
    normalization_features = np.load(FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    # Load the feature-level metadata.
    normalization_metadata_df = pd.read_csv(FEATURE_EXTRACTION_METADATA_PATH)

    normalization_metadata_df = ( normalization_metadata_df.sort_values('feature_index').reset_index(drop=True) )

    # Identify the experimental partition columns.
    normalization_partition_columns = (
        [f'protocol_a_run_{i}' for i in range(1, 6)] + [f'protocol_b_run_{i}' for i in range(1, 6)]
        + ["fallback_partition"] )

    normalization_required_columns = [ "feature_index", "segment_index", "segment_id", "recording_id", "genre",
        "acoustic_group_id", "benchmark_eligible", "protocol_b_partition" ] + normalization_partition_columns

    # Confirm that all required metadata columns are available.
    missing_normalization_columns = [ column for column in normalization_required_columns
        if column not in normalization_metadata_df.columns ]

    if missing_normalization_columns:
        raise ValueError(f'Missing normalization metadata columns: {missing_normalization_columns}')

    # Safely interpret benchmark eligibility after CSV serialization.
    benchmark_eligibility = ( normalization_metadata_df['benchmark_eligible'].astype(str).str.strip().str.lower()
    )

    if not benchmark_eligibility.isin(['true', 'false']).all():
        raise ValueError('Unexpected benchmark eligibility values.')

    normalization_metadata_df["benchmark_eligible"] = ( benchmark_eligibility.map({'true': True, 'false': False})
    )

    # Define the benchmark feature indices.
    normalization_benchmark_df = (
        normalization_metadata_df.loc[normalization_metadata_df['benchmark_eligible']].copy() )

    normalization_benchmark_indices = ( normalization_benchmark_df['feature_index'].to_numpy(dtype=np.int64) )

    # Display the normalization configuration.
    normalization_configuration_df = pd.DataFrame(NORMALIZATION_CONFIG.items(), columns=['Parameter', 'Value'])

    print("\nNORMALIZATION CONFIGURATION")
    display(normalization_configuration_df)

    # 2.9.2. Input and experimental metadata validation

    normalization_input_checks = { "Feature array is nonempty": normalization_features.shape[0] > 0,
        "Feature array is memory-mapped": isinstance(normalization_features, np.memmap),
        "Feature array is read-only": not normalization_features.flags.writeable,
        "Correct feature array numerical representation": normalization_features.dtype == np.float32,
        "Correct individual feature dimensions": normalization_features.shape[1:] == INPUT_SHAPE,
        "Expected total number of features": normalization_features.shape[0] == N_EXPECTED_SEGMENTS,
        "Metadata observations match feature observations":
            len(normalization_metadata_df) == normalization_features.shape[0],
        "Complete required normalization metadata":
            not normalization_metadata_df[normalization_required_columns].isna().any().any(),
        "Unique feature indices": normalization_metadata_df["feature_index"].is_unique,
        "Continuous feature indices": np.array_equal( normalization_metadata_df["feature_index"].to_numpy(),
                np.arange(normalization_features.shape[0]) ), "Correct feature-to-segment index correspondence":
            np.array_equal( normalization_metadata_df["feature_index"].to_numpy(),
                normalization_metadata_df["segment_index"].to_numpy() ), "Unique segment identifiers":
            normalization_metadata_df["segment_id"].is_unique, "All expected musical genres represented":
            normalization_metadata_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'],
        "Valid normalization epsilon": np.isfinite(NORMALIZATION_EPSILON) and NORMALIZATION_EPSILON > 0,
        "Valid normalization batch size": NORMALIZATION_BATCH_SIZE > 0, "Nonempty benchmark subset":
            len(normalization_benchmark_indices) > 0, "Unique benchmark feature indices":
            len(np.unique(normalization_benchmark_indices)) == len(normalization_benchmark_indices),
        "Benchmark subset represents all musical genres":
            normalization_benchmark_df['genre'].nunique() == PREPROCESSING_CONFIG['expected_num_classes'],
        "Benchmark observations belong to Protocol A initial training":
            normalization_benchmark_df['protocol_a_run_1'].eq('train').all(),
        "Benchmark observations belong to Protocol B initial training":
            normalization_benchmark_df['protocol_b_run_1'].eq('train').all(),
        "Benchmark observations belong to fallback training":
            normalization_benchmark_df['fallback_partition'].eq('train').all(),
        "Benchmark excludes the independent test partition":
            normalization_benchmark_df['protocol_b_partition'].eq('development').all(),
        "Original features stored before dataset normalization":
            PREPROCESSING_CONFIG["store_before_zscore"] is True, "No permanent normalized dataset configured":
            NORMALIZATION_CONFIG["store_normalized_dataset"] is False }

    normalization_input_validation_df = pd.DataFrame({
        "Validation check": list(normalization_input_checks.keys()),
        "Passed": list(normalization_input_checks.values()) })

    print("\nNORMALIZATION INPUT VALIDATION")
    display(normalization_input_validation_df)

    print(f'Passed input checks: {sum(normalization_input_checks.values())}/{len(normalization_input_checks)}')

    if not all(normalization_input_checks.values()):
        raise ValueError('Normalization input validation failed.')

    print("\nNormalization inputs validated successfully.")

    # 2.9.3. Feature index validation function

    # 2.9.4. Numerically stable batch statistics

    # 2.9.5. Training-specific normalization parameter estimation

    # 2.9.6. Application of training-derived normalization parameters

    # 2.9.7. Experimental partition index retrieval

    # 2.9.8. Training partition normalization wrapper

    print("\nReusable normalization functions defined successfully.")
    print("No protocol-specific normalization parameters were fitted.")
    print("Original Log-Mel features remain unchanged.")
    print(f"Normalization epsilon: {NORMALIZATION_EPSILON:.1e}")

    # ---- Source notebook code cell 37 ----
    print("\n[Preprocessing stage 37]", flush=True)
    # 2.9.9. Synthetic normalization validation

    print("\n" + "=" * 75)
    print("SYNTHETIC NORMALIZATION VALIDATION")

    # Construct a small dataset with known numerical properties.
    synthetic_features = np.array( [ [[[1.0], [2.0]], [[3.0], [4.0]]], [[[5.0], [6.0]], [[7.0], [8.0]]],
            [[[100.0], [110.0]], [[120.0], [130.0]]] ], dtype=np.float32 )

    # Preserve an independent copy to detect unintended modifications.
    synthetic_original_copy = synthetic_features.copy()

    # Only the first two observations belong to the synthetic training set.
    synthetic_training_indices = np.array([0, 1], dtype=np.int64)

    # The third observation represents independent data.
    synthetic_independent_indices = np.array([2], dtype=np.int64)

    synthetic_training_features = synthetic_features[synthetic_training_indices]

    synthetic_independent_features = synthetic_features[synthetic_independent_indices]

    # Calculate direct reference statistics using NumPy.
    synthetic_reference_mean = float(np.mean(synthetic_training_features, dtype=np.float64))

    synthetic_reference_std = float(np.std(synthetic_training_features, dtype=np.float64, ddof=0))

    # Estimate parameters using different batch sizes.
    synthetic_parameters_batch_1 = fit_global_zscore( synthetic_features, synthetic_training_indices,
        batch_size=1, epsilon=NORMALIZATION_EPSILON )

    synthetic_parameters_batch_2 = fit_global_zscore( synthetic_features, synthetic_training_indices,
        batch_size=2, epsilon=NORMALIZATION_EPSILON )

    # Apply the training-derived parameters to both partitions.
    synthetic_normalized_training = apply_global_zscore(synthetic_training_features, synthetic_parameters_batch_1)

    synthetic_normalized_independent = apply_global_zscore( synthetic_independent_features,
        synthetic_parameters_batch_1 )

    # Calculate a direct reference transformation.
    synthetic_reference_independent = ( (
            synthetic_independent_features.astype(np.float64) - synthetic_reference_mean ) / (
            synthetic_reference_std + NORMALIZATION_EPSILON ) ).astype(np.float32)

    # 2.9.10. Invalid input handling tests

    def raises_expected_exception(function, expected_exception):
        """
        Confirm that an invalid operation raises the expected exception.
        """
        try:
            function()
        except expected_exception:
            return True
        except Exception:
            return False
        return False

    synthetic_constant_features = np.ones((2, 2, 2, 1), dtype=np.float32)

    synthetic_nonfinite_features = synthetic_features.copy()
    synthetic_nonfinite_features[0, 0, 0, 0] = np.nan

    synthetic_normalization_checks = { "Correct known synthetic training mean":
            np.isclose(synthetic_parameters_batch_1['mean'], 4.5, atol=1e-12), "Agreement with direct NumPy mean":
            np.isclose(synthetic_parameters_batch_1['mean'], synthetic_reference_mean, atol=1e-12),
        "Agreement with direct NumPy population standard deviation":
            np.isclose(synthetic_parameters_batch_1['std'], synthetic_reference_std, atol=1e-12),
        "Correct number of training feature observations": synthetic_parameters_batch_1["n_features"] == 2,
        "Correct number of training feature values": synthetic_parameters_batch_1["n_values"] == 8,
        "Consistent mean across different batch sizes":
            np.isclose(synthetic_parameters_batch_1['mean'], synthetic_parameters_batch_2['mean'], atol=1e-12),
        "Consistent standard deviation across different batch sizes":
            np.isclose(synthetic_parameters_batch_1['std'], synthetic_parameters_batch_2['std'], atol=1e-12),
        "Normalized training mean approximately zero":
            np.isclose(np.mean(synthetic_normalized_training, dtype=np.float64), 0.0, atol=1e-06),
        "Normalized training standard deviation approximately one":
            np.isclose(np.std(synthetic_normalized_training, dtype=np.float64), 1.0, atol=1e-06),
        "Independent observations use training-derived parameters":
            np.allclose(synthetic_normalized_independent, synthetic_reference_independent, atol=1e-06),
        "Independent observations are not independently centered":
            not np.isclose(np.mean(synthetic_normalized_independent), 0.0, atol=1e-06),
        "Original synthetic feature values remain unchanged":
            np.array_equal(synthetic_features, synthetic_original_copy), "Original feature dimensions preserved":
            synthetic_normalized_training.shape == synthetic_training_features.shape,
        "Correct normalized output numerical representation": synthetic_normalized_training.dtype == np.float32,
        "All normalized training values are finite": np.isfinite(synthetic_normalized_training).all(),
        "Empty training indices rejected": raises_expected_exception(
                lambda: fit_global_zscore(synthetic_features, np.array([], dtype=np.int64)), ValueError ),
        "Duplicate training indices rejected": raises_expected_exception(
                lambda: fit_global_zscore(synthetic_features, np.array([0, 0], dtype=np.int64)), ValueError ),
        "Negative training indices rejected": raises_expected_exception(
                lambda: fit_global_zscore(synthetic_features, np.array([-1], dtype=np.int64)), IndexError ),
        "Out-of-range training indices rejected": raises_expected_exception(
                lambda: fit_global_zscore(synthetic_features, np.array([3], dtype=np.int64)), IndexError ),
        "Non-integer training indices rejected":
            raises_expected_exception(lambda: fit_global_zscore(synthetic_features, np.array([0.5])), TypeError),
        "Zero-variance training features rejected": raises_expected_exception(
                lambda: fit_global_zscore(synthetic_constant_features, np.array([0, 1], dtype=np.int64)),
                ValueError ), "Non-finite training features rejected": raises_expected_exception(
                lambda: fit_global_zscore(synthetic_nonfinite_features, np.array([0, 1], dtype=np.int64)),
                ValueError ), "Non-finite transformation inputs rejected": raises_expected_exception(
                lambda: apply_global_zscore(synthetic_nonfinite_features, synthetic_parameters_batch_1),
                ValueError ) }

    synthetic_normalization_validation_df = pd.DataFrame({
        "Validation check": list(synthetic_normalization_checks.keys()),
        "Passed": list(synthetic_normalization_checks.values()) })

    display(synthetic_normalization_validation_df)

    print( f"\nPassed synthetic checks: " f"{sum(synthetic_normalization_checks.values())}/"
        f"{len(synthetic_normalization_checks)}" )

    if not all(synthetic_normalization_checks.values()):
        raise ValueError('Synthetic normalization validation failed.')

    # 2.9.11. Synthetic numerical results

    synthetic_normalization_summary_df = pd.DataFrame({ "Metric": [ "Expected training mean",
            "Estimated training mean", "Expected training standard deviation",
            "Estimated training standard deviation", "Normalized training mean",
            "Normalized training standard deviation", "Original independent feature mean",
            "Normalized independent feature mean" ], "Value": [ synthetic_reference_mean,
            synthetic_parameters_batch_1["mean"], synthetic_reference_std, synthetic_parameters_batch_1["std"],
            float(np.mean(synthetic_normalized_training, dtype=np.float64)),
            float(np.std(synthetic_normalized_training, dtype=np.float64)),
            float(np.mean(synthetic_independent_features, dtype=np.float64)),
            float(np.mean(synthetic_normalized_independent, dtype=np.float64)) ] })

    print("\nSYNTHETIC NORMALIZATION SUMMARY")
    display(synthetic_normalization_summary_df)

    print("\nSynthetic normalization validated successfully.")

    # ---- Source notebook code cell 38 ----
    print("\n[Preprocessing stage 38]", flush=True)
    # 2.9.12. Benchmark normalization parameter estimation

    print("\n" + "=" * 75)
    print("BENCHMARK FEATURE NORMALIZATION")

    benchmark_normalization_start = perf_counter()

    # Record the original feature file properties.
    original_feature_file_stat = FEATURES_PATH.stat()

    original_feature_file_size = original_feature_file_stat.st_size
    original_feature_file_mtime = original_feature_file_stat.st_mtime_ns

    # Calculate a checksum for the complete original feature file.
    from src.integrity import file_sha256 as calculate_file_sha256

    original_feature_checksum = calculate_file_sha256(FEATURES_PATH)

    # Fit temporary normalization parameters using benchmark data only.
    benchmark_normalization_parameters = fit_global_zscore( normalization_features,
        normalization_benchmark_indices, batch_size=NORMALIZATION_BATCH_SIZE, epsilon=NORMALIZATION_EPSILON,
        minimum_std=NORMALIZATION_CONFIG['minimum_standard_deviation'] )

    benchmark_normalization_parameters["purpose"] = ( "temporary_computational_and_numerical_validation" )

    print("\nTEMPORARY BENCHMARK NORMALIZATION PARAMETERS")

    benchmark_parameters_df = pd.DataFrame( benchmark_normalization_parameters.items(),
        columns=["Parameter", "Value"] )

    display(benchmark_parameters_df)

    # 2.9.13. Batch-wise normalization assessment

    normalized_count = 0
    normalized_mean = 0.0
    normalized_m2 = 0.0

    original_benchmark_min = np.inf
    original_benchmark_max = -np.inf

    normalized_benchmark_min = np.inf
    normalized_benchmark_max = -np.inf

    normalized_feature_count = 0
    normalized_nonfinite_count = 0

    maximum_inverse_reconstruction_error = 0.0

    normalization_shape_valid = True
    normalization_dtype_valid = True

    # Retain a small deterministic sample for visualization only.
    visualization_rng = np.random.default_rng(RANDOM_SEED)

    original_visualization_samples = []
    normalized_visualization_samples = []

    normalization_application_start = perf_counter()

    for start in progress_bar( range(0, len(normalization_benchmark_indices), NORMALIZATION_BATCH_SIZE),
        desc="Validating normalized benchmark features", unit="batch" ):
        batch_indices = normalization_benchmark_indices[start:start + NORMALIZATION_BATCH_SIZE]
        original_batch = normalization_features[batch_indices]
        normalized_batch = apply_global_zscore(original_batch, benchmark_normalization_parameters)

        # Validate the normalized batch representation.
        normalization_shape_valid &= ( normalized_batch.shape == original_batch.shape )
        normalization_dtype_valid &= ( normalized_batch.dtype == np.float32 )
        normalized_feature_count += normalized_batch.shape[0]
        normalized_nonfinite_count += int(np.count_nonzero(~np.isfinite(normalized_batch)))

        # Update the original and normalized numerical ranges.
        original_benchmark_min = min(original_benchmark_min, float(original_batch.min()))
        original_benchmark_max = max(original_benchmark_max, float(original_batch.max()))
        normalized_benchmark_min = min(normalized_benchmark_min, float(normalized_batch.min()))
        normalized_benchmark_max = max(normalized_benchmark_max, float(normalized_batch.max()))

        # Calculate normalized global statistics using float64 precision.
        normalized_batch_float64 = normalized_batch.astype(np.float64)
        batch_count = normalized_batch_float64.size
        batch_mean = float(np.mean(normalized_batch_float64))
        batch_m2 = float(np.sum(np.square(normalized_batch_float64 - batch_mean), dtype=np.float64))
        normalized_count, normalized_mean, normalized_m2 = ( combine_population_statistics( normalized_count,
                normalized_mean, normalized_m2, batch_count, batch_mean, batch_m2 ) )

        # Invert the transformation to assess numerical reconstruction.
        reconstructed_batch = ( normalized_batch_float64 * benchmark_normalization_parameters['denominator']
            + benchmark_normalization_parameters["mean"] )
        batch_reconstruction_error = float(np.max(np.abs(reconstructed_batch - original_batch)))
        maximum_inverse_reconstruction_error = max(maximum_inverse_reconstruction_error, batch_reconstruction_error)

        # Sample feature values for visualization.
        # These samples are not used to estimate normalization parameters.
        original_flat = original_batch.reshape(-1)
        normalized_flat = normalized_batch.reshape(-1)
        sample_size = min(2048, original_flat.size)
        sample_positions = visualization_rng.choice(original_flat.size, size=sample_size, replace=False)
        original_visualization_samples.append(original_flat[sample_positions].copy())
        normalized_visualization_samples.append(normalized_flat[sample_positions].copy())

        # Release temporary batch arrays.
        del ( original_batch, normalized_batch, normalized_batch_float64, reconstructed_batch, original_flat,
            normalized_flat )

    normalization_application_seconds = ( perf_counter() - normalization_application_start )

    normalized_global_std = float(np.sqrt(max(normalized_m2 / normalized_count, 0.0)))

    # Combine the small visualization samples.
    original_normalization_plot_values = np.concatenate(original_visualization_samples)

    normalized_normalization_plot_values = np.concatenate(normalized_visualization_samples)

    del ( original_visualization_samples, normalized_visualization_samples )

    # 2.9.14. Benchmark normalization summary

    benchmark_normalization_summary = {
        "benchmark_recordings": int(normalization_benchmark_df['recording_id'].nunique()),
        "benchmark_acoustic_groups": int(normalization_benchmark_df['acoustic_group_id'].nunique()),
        "benchmark_genres": int(normalization_benchmark_df['genre'].nunique()),
        "benchmark_features": int(len(normalization_benchmark_indices)),
        "normalized_features": int(normalized_feature_count), "normalized_feature_values": int(normalized_count),
        "original_global_mean": float(benchmark_normalization_parameters['mean']),
        "original_global_std": float(benchmark_normalization_parameters['std']),
        "original_global_min": float(original_benchmark_min),
        "original_global_max": float(original_benchmark_max), "normalized_global_mean": float(normalized_mean),
        "normalized_global_std": float(normalized_global_std),
        "normalized_global_min": float(normalized_benchmark_min),
        "normalized_global_max": float(normalized_benchmark_max),
        "nonfinite_normalized_values": int(normalized_nonfinite_count),
        "maximum_inverse_reconstruction_error_db": float(maximum_inverse_reconstruction_error),
        "parameter_estimation_seconds": float(benchmark_normalization_parameters['fit_seconds']),
        "normalization_and_validation_seconds": float(normalization_application_seconds),
        "visualization_sample_values": int(original_normalization_plot_values.size) }

    benchmark_normalization_summary_df = pd.DataFrame( benchmark_normalization_summary.items(),
        columns=["Metric", "Value"] )

    print("\nBENCHMARK NORMALIZATION SUMMARY")
    display(benchmark_normalization_summary_df)

    print(f'\nNormalized global mean: {normalized_mean:.10f}')

    print(f'Normalized global standard deviation: {normalized_global_std:.10f}')

    print(f'Maximum inverse reconstruction error: {maximum_inverse_reconstruction_error:.10f} dB')

    # 2.9.15. Original feature preservation validation

    final_feature_file_stat = FEATURES_PATH.stat()

    final_feature_checksum = calculate_file_sha256(FEATURES_PATH)

    normalization_original_file_preserved = ( original_feature_file_size == final_feature_file_stat.st_size
        and original_feature_file_mtime == final_feature_file_stat.st_mtime_ns
        and original_feature_checksum == final_feature_checksum )

    print("\nORIGINAL FEATURE FILE PRESERVATION")

    print(f'Original SHA-256: {original_feature_checksum}')

    print(f'Final SHA-256:    {final_feature_checksum}')

    print(f'Original feature file preserved: {normalization_original_file_preserved}')

    # 2.9.16. Benchmark normalization validation

    benchmark_normalization_checks = { "All benchmark features processed":
            normalized_feature_count == len(normalization_benchmark_indices),
        "Correct number of normalized feature values":
            normalized_count == len(normalization_benchmark_indices) * np.prod(INPUT_SHAPE),
        "Correct number of fitted feature values":
            normalized_count == benchmark_normalization_parameters['n_values'], "Finite original global mean":
            np.isfinite(benchmark_normalization_parameters['mean']),
        "Positive original global standard deviation": benchmark_normalization_parameters["std"] > 0,
        "Normalized global mean approximately zero": np.isclose(normalized_mean, 0.0, atol=1e-06),
        "Normalized global standard deviation approximately one":
            np.isclose(normalized_global_std, 1.0, atol=1e-06), "No non-finite normalized feature values":
            normalized_nonfinite_count == 0, "Original feature dimensions preserved": normalization_shape_valid,
        "Correct normalized feature numerical representation": normalization_dtype_valid,
        "Accurate inverse normalization reconstruction": maximum_inverse_reconstruction_error < 1e-4,
        "Correct normalized minimum": np.isclose( normalized_benchmark_min, (
                    original_benchmark_min - benchmark_normalization_parameters['mean'] )
                / benchmark_normalization_parameters["denominator"], atol=1e-5 ), "Correct normalized maximum":
            np.isclose( normalized_benchmark_max, (
                    original_benchmark_max - benchmark_normalization_parameters['mean'] )
                / benchmark_normalization_parameters["denominator"], atol=1e-5 ),
        "Original feature file preserved": normalization_original_file_preserved,
        "Original feature array remains read-only": not normalization_features.flags.writeable,
        "Independent test excluded from benchmark normalization":
            normalization_benchmark_df['protocol_b_partition'].eq('development').all() }

    benchmark_normalization_validation_df = pd.DataFrame({
        "Validation check": list(benchmark_normalization_checks.keys()),
        "Passed": list(benchmark_normalization_checks.values()) })

    print("\nBENCHMARK NORMALIZATION VALIDATION")
    display(benchmark_normalization_validation_df)

    print( f"Passed benchmark checks: " f"{sum(benchmark_normalization_checks.values())}/"
        f"{len(benchmark_normalization_checks)}" )

    if not all(benchmark_normalization_checks.values()):
        raise ValueError('Benchmark normalization validation failed.')

    print("\nBenchmark normalization validated successfully.")

    # ---- Source notebook code cell 39 ----
    print("\n[Preprocessing stage 39]", flush=True)
    # 2.9.17. Original and normalized feature distributions

    print("\n" + "=" * 75)
    print("FEATURE NORMALIZATION VISUALIZATION")

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Original Log-Mel feature distribution.
    axes[0].hist(original_normalization_plot_values, bins=70, color='steelblue', edgecolor='black', alpha=0.8)

    axes[0].axvline( benchmark_normalization_parameters["mean"], color="red", linestyle="--", linewidth=2, label=(
            f"Global mean = " f"{benchmark_normalization_parameters['mean']:.2f} dB" ) )

    axes[0].set_title('Original Log-Mel Feature Distribution')

    axes[0].set_xlabel('Log-Mel spectral power (dB)')

    axes[0].set_ylabel('Number of sampled feature values')

    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # Normalized feature distribution.
    axes[1].hist(normalized_normalization_plot_values, bins=70, color='darkorange', edgecolor='black', alpha=0.8)

    axes[1].axvline(0.0, color='red', linestyle='--', linewidth=2, label='Expected global mean = 0')

    axes[1].set_title('Global Z-score Normalized Feature Distribution')

    axes[1].set_xlabel('Normalized feature value')

    axes[1].set_ylabel('Number of sampled feature values')

    axes[1].legend()
    axes[1].grid(alpha=0.2)

    fig.suptitle('Feature Normalization — Benchmark-Eligible Subset', fontsize=15, fontweight='bold')

    plt.tight_layout()
    save_current_figure()

    # 2.9.18. Representative spectrogram normalization

    # Select a deterministic benchmark-eligible example.
    normalization_example = ( normalization_benchmark_df.sort_values('feature_index').iloc[0] )

    normalization_example_index = int(normalization_example['feature_index'])

    original_example_spectrogram = np.asarray(normalization_features[normalization_example_index])

    normalized_example_spectrogram = apply_global_zscore( original_example_spectrogram,
        benchmark_normalization_parameters )

    # Use equivalent color limits for both representations.
    original_vmin = float(original_example_spectrogram.min())

    original_vmax = float(original_example_spectrogram.max())

    normalized_vmin = ( original_vmin - benchmark_normalization_parameters['mean']
    ) / benchmark_normalization_parameters["denominator"]

    normalized_vmax = ( original_vmax - benchmark_normalization_parameters['mean']
    ) / benchmark_normalization_parameters["denominator"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)

    original_image = librosa.display.specshow( original_example_spectrogram[:, :, 0], sr=SAMPLE_RATE,
        hop_length=PREPROCESSING_CONFIG["hop_length"], x_axis="time", y_axis="mel",
        fmin=PREPROCESSING_CONFIG["fmin"], fmax=PREPROCESSING_CONFIG["fmax"], cmap="magma", vmin=original_vmin,
        vmax=original_vmax, ax=axes[0] )

    axes[0].set_title('Original Log-Mel Spectrogram')

    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Frequency (Hz)")

    fig.colorbar(original_image, ax=axes[0], label='Relative spectral power (dB)')

    normalized_image = librosa.display.specshow( normalized_example_spectrogram[:, :, 0], sr=SAMPLE_RATE,
        hop_length=PREPROCESSING_CONFIG["hop_length"], x_axis="time", y_axis="mel",
        fmin=PREPROCESSING_CONFIG["fmin"], fmax=PREPROCESSING_CONFIG["fmax"], cmap="magma", vmin=normalized_vmin,
        vmax=normalized_vmax, ax=axes[1] )

    axes[1].set_title('Global Z-score Normalized Spectrogram')

    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Frequency (Hz)")

    fig.colorbar(normalized_image, ax=axes[1], label='Normalized feature value')

    fig.suptitle( "Preservation of Time-Frequency Structure\n" f"{normalization_example['segment_id']}",
        fontsize=14, fontweight="bold" )

    save_current_figure()

    # Display the selected example's numerical statistics.
    normalization_example_summary_df = pd.DataFrame({
        "Statistic": ['Minimum', 'Maximum', 'Mean', 'Standard deviation'], "Original Log-Mel": [
            float(original_example_spectrogram.min()), float(original_example_spectrogram.max()),
            float(np.mean(original_example_spectrogram, dtype=np.float64)),
            float(np.std(original_example_spectrogram, dtype=np.float64)) ], "Normalized": [
            float(normalized_example_spectrogram.min()), float(normalized_example_spectrogram.max()),
            float(np.mean(normalized_example_spectrogram, dtype=np.float64)),
            float(np.std(normalized_example_spectrogram, dtype=np.float64)) ] })

    print("\nREPRESENTATIVE SPECTROGRAM STATISTICS")
    print(f"Selected segment: {normalization_example['segment_id']}")

    display(normalization_example_summary_df)

    # 2.9.19. Affine normalization transformation

    # Select a small subset of paired values for visualization.
    scatter_rng = np.random.default_rng(RANDOM_SEED)

    scatter_sample_indices = scatter_rng.choice( original_normalization_plot_values.size,
        size=min(2000, original_normalization_plot_values.size), replace=False )

    scatter_original_values = ( original_normalization_plot_values[scatter_sample_indices] )

    scatter_normalized_values = ( normalized_normalization_plot_values[scatter_sample_indices] )

    # Calculate the expected mathematical transformation.
    transformation_x = np.linspace(original_benchmark_min, original_benchmark_max, 200)

    transformation_y = ( transformation_x - benchmark_normalization_parameters['mean']
    ) / benchmark_normalization_parameters["denominator"]

    plt.figure(figsize=(10, 5))

    plt.scatter( scatter_original_values, scatter_normalized_values, s=10, alpha=0.3, color="steelblue",
        label="Observed transformed feature values" )

    plt.plot( transformation_x, transformation_y, color="darkorange", linewidth=2,
        label="Expected global Z-score transformation" )

    plt.axhline(0.0, color='gray', linestyle='--', alpha=0.6)

    plt.axvline(benchmark_normalization_parameters['mean'], color='gray', linestyle='--', alpha=0.6)

    plt.title('Global Z-score Normalization as an Affine Transformation', fontsize=13, fontweight='bold')

    plt.xlabel("Original Log-Mel feature value (dB)")
    plt.ylabel("Normalized feature value")

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    save_current_figure()

    print("\nNormalization visualization completed successfully.")

    # ---- Source notebook code cell 40 ----
    print("\n[Preprocessing stage 40]", flush=True)
    # 2.9.20. Consolidated normalization strategy validation

    print("\n" + "=" * 75)
    print("CONSOLIDATED NORMALIZATION STRATEGY VALIDATION")

    consolidated_normalization_checks = { "All normalization input checks passed":
            all(normalization_input_checks.values()), "All synthetic normalization checks passed":
            all(synthetic_normalization_checks.values()), "All benchmark normalization checks passed":
            all(benchmark_normalization_checks.values()), "Original feature collection remains unchanged":
            normalization_original_file_preserved, "Original feature array remains read-only":
            not normalization_features.flags.writeable, "Correct original feature array dimensions":
            normalization_features.shape == (N_EXPECTED_SEGMENTS, *INPUT_SHAPE),
        "Correct original feature numerical representation": normalization_features.dtype == np.float32,
        "Global Z-score normalization configured": NORMALIZATION_CONFIG["method"] == "global_zscore",
        "Training-only normalization fit scope configured": NORMALIZATION_CONFIG["fit_scope"] == "training_only",
        "Population standard deviation configured": NORMALIZATION_CONFIG["variance_ddof"] == 0,
        "Float64 statistical precision configured": NORMALIZATION_CONFIG["statistics_dtype"] == "float64",
        "Float32 normalized output configured": NORMALIZATION_CONFIG["output_dtype"] == "float32",
        "Benchmark excludes the independent test partition":
            normalization_benchmark_df['protocol_b_partition'].eq('development').all(),
        "Benchmark belongs to initial training partitions": all(
                normalization_benchmark_df[column].eq('train').all()
                for column in ['protocol_a_run_1', 'protocol_b_run_1', 'fallback_partition'] ),
        "Protocol-specific parameter fitting deferred":
            not NORMALIZATION_CONFIG['fit_protocol_parameters_during_preprocessing'],
        "Permanent normalized dataset storage disabled": not NORMALIZATION_CONFIG['store_normalized_dataset'],
        "Representative normalized spectrogram dimensions preserved":
            normalized_example_spectrogram.shape == original_example_spectrogram.shape,
        "Representative normalized spectrogram contains finite values":
            np.isfinite(normalized_example_spectrogram).all(),
        "Normalization parameter estimation function available": callable(fit_global_zscore),
        "Normalization transformation function available": callable(apply_global_zscore),
        "Experimental normalization wrapper available": callable(fit_experimental_normalization) }

    consolidated_normalization_validation_df = pd.DataFrame({
        "Validation check": list(consolidated_normalization_checks.keys()),
        "Passed": list(consolidated_normalization_checks.values()) })

    display(consolidated_normalization_validation_df)

    print( f"\nPassed consolidated checks: " f"{sum(consolidated_normalization_checks.values())}/"
        f"{len(consolidated_normalization_checks)}" )

    if not all(consolidated_normalization_checks.values()):
        raise ValueError('Consolidated normalization strategy validation failed.')

    # 2.9.21. Normalization strategy summary

    normalization_summary = { "normalization_method": "global_zscore", "normalization_fit_scope": "training_only",
        "normalization_epsilon": float(NORMALIZATION_EPSILON), "variance_ddof": 0, "statistics_dtype": "float64",
        "normalized_output_dtype": "float32", "normalization_batch_size": int(NORMALIZATION_BATCH_SIZE),
        "original_feature_array_shape": [int(dimension) for dimension in normalization_features.shape],
        "original_feature_dtype": str(normalization_features.dtype), "original_feature_file_sha256": (
            original_feature_checksum ),
        "original_feature_file_preserved": bool(normalization_original_file_preserved),
        "benchmark_recordings": int(normalization_benchmark_df['recording_id'].nunique()),
        "benchmark_acoustic_groups": int(normalization_benchmark_df['acoustic_group_id'].nunique()),
        "benchmark_features": int(len(normalization_benchmark_indices)),
        "benchmark_feature_values": int(normalized_count),
        "benchmark_normalized_global_mean": float(normalized_mean),
        "benchmark_normalized_global_std": float(normalized_global_std),
        "benchmark_nonfinite_normalized_values": int(normalized_nonfinite_count),
        "benchmark_maximum_inverse_reconstruction_error_db": float(maximum_inverse_reconstruction_error),
        "benchmark_parameter_estimation_seconds": float(benchmark_normalization_parameters['fit_seconds']),
        "benchmark_normalization_and_validation_seconds": float(normalization_application_seconds),
        "benchmark_parameters_retained_for_training": False, "protocol_specific_parameters_fitted": False,
        "permanent_normalized_dataset_generated": False,
        "input_checks_passed": int(sum(normalization_input_checks.values())),
        "input_checks_total": int(len(normalization_input_checks)),
        "synthetic_checks_passed": int(sum(synthetic_normalization_checks.values())),
        "synthetic_checks_total": int(len(synthetic_normalization_checks)),
        "benchmark_checks_passed": int(sum(benchmark_normalization_checks.values())),
        "benchmark_checks_total": int(len(benchmark_normalization_checks)),
        "consolidated_checks_passed": int(sum(consolidated_normalization_checks.values())),
        "consolidated_checks_total": int(len(consolidated_normalization_checks)),
        "total_elapsed_seconds": float(perf_counter() - normalization_section_start) }

    normalization_summary_df = pd.DataFrame(normalization_summary.items(), columns=['Metric', 'Value'])

    print("\nFINAL NORMALIZATION STRATEGY SUMMARY")
    display(normalization_summary_df)

    # 2.9.22. Normalization strategy serialization

    normalization_serialization_payload = { "configuration": NORMALIZATION_CONFIG,
        "summary": normalization_summary, "validation": {
            "input": {key: bool(value) for key, value in normalization_input_checks.items()},
            "synthetic": {key: bool(value) for key, value in synthetic_normalization_checks.items()},
            "benchmark": {key: bool(value) for key, value in benchmark_normalization_checks.items()},
            "consolidated": {key: bool(value) for key, value in consolidated_normalization_checks.items()} } }

    # Serialize the normalization methodology and validation results.
    # Temporary benchmark fitting parameters are intentionally excluded.
    with open(NORMALIZATION_SUMMARY_PATH, 'w', encoding='utf-8') as file:
        json.dump(normalization_serialization_payload, file, indent=4, allow_nan=False)

    # Validate the serialized normalization strategy.
    with open(NORMALIZATION_SUMMARY_PATH, 'r', encoding='utf-8') as file:
        reloaded_normalization_summary = json.load(file)

    normalization_serialization_valid = ( reloaded_normalization_summary == normalization_serialization_payload )

    if not normalization_serialization_valid:
        raise ValueError('Serialized normalization strategy validation failed.')

    # 2.9.23. Release temporary normalization artifacts

    # Remove temporary benchmark parameters and normalized examples.
    # These objects must not be reused as final model-specific parameters.
    del benchmark_normalization_parameters

    del ( original_example_spectrogram, normalized_example_spectrogram, original_normalization_plot_values,
        normalized_normalization_plot_values, scatter_original_values, scatter_normalized_values )

    # Remove the additional read-only memory-mapped array reference.
    del normalization_features

    print("\n" + "=" * 75)
    print("FINAL NORMALIZATION STRATEGY STATUS")

    print(f'Normalization strategy summary: {NORMALIZATION_SUMMARY_PATH}')

    print(f'Serialized normalization strategy valid: {normalization_serialization_valid}')

    print(f'Original feature file preserved: {normalization_original_file_preserved}')

    print(f'Total elapsed time: {perf_counter() - normalization_section_start:.2f} seconds')

    print("\nNo original audio files were modified.")
    print("No original Log-Mel feature values were modified.")
    print("No permanent normalized dataset was generated.")
    print("No protocol-specific normalization parameters were fitted.")
    print("No independent test observations were used for fitting.")
    print("Temporary benchmark normalization parameters were discarded.")

    print('\nFeature normalization strategy completed successfully.')

    print( "The original feature collection is ready for label encoding "
        "and subsequent experimental model development." )

    # ---- Source notebook code cell 43 ----
    print("\n[Preprocessing stage 43]", flush=True)
    # 2.10. LABEL ENCODING

    label_encoding_start_time = perf_counter()

    print("LABEL ENCODING")

    # 2.10.1. Label encoding configuration

    # Define the fixed class vocabulary independently of feature statistics.
    EXPECTED_GENRE_CLASSES = ( "blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop",
        "reggae", "rock", )

    LABEL_ENCODING_CONFIG = { "method": "integer_label_encoding", "class_order": "alphabetical",
        "num_classes": len(EXPECTED_GENRE_CLASSES), "target_dtype": "int32", "target_column": "class_id",
        "one_hot_encoding": False, "loss_function": "SparseCategoricalCrossentropy",
        "output_activation": "softmax", "from_logits": False, }

    FEATURE_EXTRACTION_METADATA_PATH = ( PROCESSED_DIR / "feature_extraction_metadata.csv" )

    LABEL_ENCODING_SUMMARY_PATH = ( PROCESSED_DIR / "label_encoding_summary.json" )

    TARGETS_PATH = PROCESSED_DIR / "encoded_labels.npy"

    NUM_CLASSES = LABEL_ENCODING_CONFIG["num_classes"]

    label_dtype = np.dtype(LABEL_ENCODING_CONFIG['target_dtype'])

    print("\nLABEL ENCODING CONFIGURATION")

    display(pd.DataFrame(LABEL_ENCODING_CONFIG.items(), columns=['Parameter', 'Value']))

    # 2.10.2. Load and validate the original feature collection and metadata

    # Open the canonical feature array without loading it entirely into RAM.
    label_encoding_features = np.load(FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    # Load the metadata associated with the serialized feature collection.
    label_source_metadata_df = pd.read_csv(FEATURE_EXTRACTION_METADATA_PATH)

    label_partition_columns = (
        [f'protocol_a_run_{i}' for i in range(1, 6)] + [f'protocol_b_run_{i}' for i in range(1, 6)]
        + ["fallback_partition"] )

    required_label_columns = [ "feature_index", "segment_index", "segment_id", "recording_id",
        "acoustic_group_id", "genre", "benchmark_eligible", "protocol_a_fold", "protocol_b_partition",
        "protocol_b_development_fold", ] + label_partition_columns

    missing_label_columns = [ column for column in required_label_columns
        if column not in label_source_metadata_df.columns ]

    if missing_label_columns:
        raise ValueError(f'Missing required metadata columns: {missing_label_columns}')

    # Ensure that metadata indices are valid integer identifiers.
    source_feature_indices = pd.to_numeric(label_source_metadata_df['feature_index'], errors='raise').to_numpy()

    if not np.isfinite(source_feature_indices).all():
        raise ValueError("Non-finite feature indices detected.")

    if not np.equal(source_feature_indices, np.floor(source_feature_indices)).all():
        raise ValueError("Non-integer feature indices detected.")

    # Establish the exact positional ordering of the feature array.
    label_source_metadata_df = ( label_source_metadata_df.sort_values('feature_index').reset_index(drop=True) )

    n_label_observations = len(label_source_metadata_df)

    expected_feature_indices = np.arange(n_label_observations, dtype=np.int64)

    observed_genre_classes = tuple(sorted(label_source_metadata_df['genre'].dropna().unique()))

    label_input_checks = { "Nonempty feature collection": len(label_encoding_features) > 0,
        "Feature collection is memory-mapped": isinstance(label_encoding_features, np.memmap),
        "Feature collection is read-only": not label_encoding_features.flags.writeable,
        "Correct feature numerical representation": label_encoding_features.dtype == np.dtype("float32"),
        "Correct individual feature dimensions": label_encoding_features.shape[1:] == INPUT_SHAPE,
        "Expected total number of feature observations": len(label_encoding_features) == N_EXPECTED_SEGMENTS,
        "Feature and metadata observation counts match": len(label_encoding_features) == n_label_observations,
        "Complete required metadata": not label_source_metadata_df[required_label_columns].isna().any().any(),
        "Unique feature indices": label_source_metadata_df["feature_index"].is_unique,
        "Continuous feature indices":
            np.array_equal(label_source_metadata_df['feature_index'].to_numpy(), expected_feature_indices),
        "Correct feature-to-segment index correspondence": np.array_equal(
                label_source_metadata_df["feature_index"].to_numpy(),
                label_source_metadata_df["segment_index"].to_numpy(), ), "Unique segment identifiers":
            label_source_metadata_df["segment_id"].is_unique, "Expected number of retained recordings":
            label_source_metadata_df['recording_id'].nunique() == N_CURATED_RECORDINGS,
        "Expected number of retained acoustic groups":
            label_source_metadata_df['acoustic_group_id'].nunique() == N_ACOUSTIC_GROUPS,
        "Expected musical genre vocabulary": observed_genre_classes == EXPECTED_GENRE_CLASSES,
        "Expected number of musical genre classes": len(observed_genre_classes) == NUM_CLASSES,
        "Correct number of segments per recording":
            label_source_metadata_df.groupby('recording_id').size().eq(SEGMENTS_PER_RECORDING).all(),
        "Original features stored before dataset normalization": PREPROCESSING_CONFIG["store_before_zscore"], }

    label_input_validation_df = pd.DataFrame(label_input_checks.items(), columns=['Validation check', 'Passed'])

    print("\nLABEL ENCODING INPUT VALIDATION")
    display(label_input_validation_df)

    print(f'Passed input checks: {sum(label_input_checks.values())}/{len(label_input_checks)}')

    if not all(label_input_checks.values()):
        raise RuntimeError('Label encoding input validation failed.')

    print("\nLabel encoding inputs validated successfully.")

    # 2.10.3. Construct the deterministic class mapping

    print("\n" + "=" * 75)
    print("DETERMINISTIC MUSICAL GENRE CLASS MAPPING")

    # Fit the encoder exclusively to the predefined class vocabulary.
    # No acoustic features or class frequencies are used.
    genre_label_encoder = LabelEncoder()

    genre_label_encoder.fit(list(EXPECTED_GENRE_CLASSES))

    genre_to_class = {str(genre): int(class_id) for class_id, genre in enumerate(genre_label_encoder.classes_)}

    class_to_genre = {class_id: genre for genre, class_id in genre_to_class.items()}

    class_mapping_df = pd.DataFrame({ "class_id": np.arange(NUM_CLASSES, dtype=label_dtype),
        "genre": genre_label_encoder.classes_, })

    display(class_mapping_df)

    print(f"Number of musical genre classes: {NUM_CLASSES}")
    print(f"Genre-to-class mapping: {genre_to_class}")
    print(f"Class-to-genre mapping: {class_to_genre}")

    # 2.10.4. Encode and decode the complete target collection

    print("\n" + "=" * 75)
    print("COMPLETE DATASET LABEL ENCODING")

    # Preserve all original metadata columns.
    encoded_feature_metadata_df = ( label_source_metadata_df.copy() )

    # Encode labels in the exact positional order of the feature array.
    encoded_labels = genre_label_encoder.transform(encoded_feature_metadata_df['genre'].to_numpy()).astype(label_dtype, copy=False)

    encoded_feature_metadata_df["class_id"] = encoded_labels

    # Prevent accidental modification of the canonical target array.
    encoded_labels.setflags(write=False)

    # Reconstruct the original descriptive genre labels.
    decoded_genre_labels = ( genre_label_encoder.inverse_transform(encoded_labels) )

    # Validate the complete forward and inverse transformation.
    label_roundtrip_valid = np.array_equal(decoded_genre_labels, label_source_metadata_df['genre'].to_numpy())

    print(f"Encoded target array shape: {encoded_labels.shape}")
    print(f"Encoded target array dtype: {encoded_labels.dtype}")
    print(f"Minimum class identifier: {encoded_labels.min()}")
    print(f"Maximum class identifier: {encoded_labels.max()}")
    print(f"Unique class identifiers: {np.unique(encoded_labels)}")
    print(f"Target array storage: {encoded_labels.nbytes:,} bytes")
    print(f"Target array read-only: {not encoded_labels.flags.writeable}")
    print(f"Complete label round-trip valid: {label_roundtrip_valid}")

    print("\nENCODED FEATURE METADATA PREVIEW")

    display( encoded_feature_metadata_df[
            ['feature_index', 'segment_id', 'recording_id', 'genre', 'class_id', 'acoustic_group_id'] ].head(12) )

    # 2.10.5. Validate mapping correctness and invalid input handling

    print("\n" + "=" * 75)
    print("LABEL ENCODING MATHEMATICAL VALIDATION")

    def encode_genre_labels(genre_labels):
        """Encode valid genre labels using the fixed class vocabulary."""
        genre_labels = np.asarray(genre_labels)
        if genre_labels.ndim != 1:
            raise ValueError('Genre labels must form a one-dimensional array.')
        return genre_label_encoder.transform(genre_labels).astype(label_dtype, copy=False)

    def decode_class_ids(class_ids):
        """Decode valid integer class identifiers into genre names."""
        class_ids = np.asarray(class_ids)
        if class_ids.ndim != 1:
            raise ValueError('Class identifiers must form a one-dimensional array.')
        if not np.issubdtype(class_ids.dtype, np.integer):
            raise ValueError('Class identifiers must use an integer representation.')
        if np.any(class_ids < 0) or np.any(class_ids >= NUM_CLASSES):
            raise ValueError('Class identifiers are outside the valid class range.')
        return genre_label_encoder.inverse_transform(class_ids)

    def label_input_rejected(function, values):
        """Check whether an intentionally invalid input is rejected."""
        try:
            function(values)
        except (ValueError, TypeError):
            return True
        return False

    expected_class_ids = np.arange(NUM_CLASSES, dtype=label_dtype)

    label_mapping_checks = { "Deterministic alphabetical class vocabulary":
            tuple(genre_label_encoder.classes_) == EXPECTED_GENRE_CLASSES,
        "Expected number of forward mapping entries": len(genre_to_class) == NUM_CLASSES,
        "Expected number of inverse mapping entries": len(class_to_genre) == NUM_CLASSES,
        "Unique class identifiers": len(set(genre_to_class.values())) == NUM_CLASSES,
        "Continuous class identifiers": np.array_equal(sorted(class_to_genre), expected_class_ids),
        "Correct forward vocabulary transformation":
            np.array_equal(encode_genre_labels(EXPECTED_GENRE_CLASSES), expected_class_ids),
        "Correct inverse vocabulary transformation":
            np.array_equal(decode_class_ids(expected_class_ids), np.asarray(EXPECTED_GENRE_CLASSES)),
        "Forward and inverse mappings are consistent":
            all((class_to_genre[class_id] == genre for genre, class_id in genre_to_class.items())),
        "Complete dataset label round-trip valid": label_roundtrip_valid, "Unknown genre labels rejected":
            label_input_rejected(encode_genre_labels, ['unknown_genre']), "Negative class identifiers rejected":
            label_input_rejected(decode_class_ids, [-1]), "Out-of-range class identifiers rejected":
            label_input_rejected(decode_class_ids, [NUM_CLASSES]), "Non-integer class identifiers rejected":
            label_input_rejected(decode_class_ids, [1.5]), "Non-numerical class identifiers rejected":
            label_input_rejected(decode_class_ids, ['jazz']), "Multidimensional class identifiers rejected":
            label_input_rejected(decode_class_ids, [[0, 1]]), "Multidimensional genre labels rejected":
            label_input_rejected(encode_genre_labels, [['blues', 'jazz']]), }

    label_mapping_validation_df = pd.DataFrame(label_mapping_checks.items(), columns=['Validation check', 'Passed'])

    display(label_mapping_validation_df)

    print(f'Passed mapping checks: {sum(label_mapping_checks.values())}/{len(label_mapping_checks)}')

    if not all(label_mapping_checks.values()):
        raise RuntimeError("Class mapping validation failed.")

    # 2.10.6. Recording and acoustic group label consistency

    print("\n" + "=" * 75)
    print("RECORDING AND ACOUSTIC GROUP LABEL CONSISTENCY")

    recording_label_consistency_df = ( encoded_feature_metadata_df.groupby('recording_id').agg(
            segments=("segment_id", "size"), unique_genres=("genre", "nunique"),
            unique_class_ids=("class_id", "nunique"), acoustic_groups=("acoustic_group_id", "nunique"), )
        .reset_index() )

    acoustic_group_label_consistency_df = ( encoded_feature_metadata_df.groupby('acoustic_group_id').agg(
            recordings=("recording_id", "nunique"), segments=("segment_id", "size"),
            unique_genres=("genre", "nunique"), unique_class_ids=("class_id", "nunique"), ) .reset_index() )

    label_consistency_checks = { "All recordings inspected":
            len(recording_label_consistency_df) == N_CURATED_RECORDINGS, "All acoustic groups inspected":
            len(acoustic_group_label_consistency_df) == N_ACOUSTIC_GROUPS, "Expected segment count per recording":
            recording_label_consistency_df['segments'].eq(SEGMENTS_PER_RECORDING).all(),
        "Single descriptive genre per recording": recording_label_consistency_df['unique_genres'].eq(1).all(),
        "Single numerical class per recording": recording_label_consistency_df['unique_class_ids'].eq(1).all(),
        "Single acoustic group per recording": recording_label_consistency_df['acoustic_groups'].eq(1).all(),
        "Single descriptive genre per retained acoustic group":
            acoustic_group_label_consistency_df['unique_genres'].eq(1).all(),
        "Single numerical class per retained acoustic group":
            acoustic_group_label_consistency_df['unique_class_ids'].eq(1).all(), }

    label_consistency_validation_df = pd.DataFrame( label_consistency_checks.items(),
        columns=["Validation check", "Passed"], )

    display(label_consistency_validation_df)

    print(f'Passed consistency checks: {sum(label_consistency_checks.values())}/{len(label_consistency_checks)}')

    if not all(label_consistency_checks.values()):
        raise RuntimeError('Recording or acoustic group label inconsistency detected.')

    # 2.10.7. Class distribution analysis and preservation

    print("\n" + "=" * 75)
    print("ENCODED CLASS DISTRIBUTION")

    encoded_class_distribution_df = ( encoded_feature_metadata_df.groupby(['class_id', 'genre']).agg(
            recordings=("recording_id", "nunique"), segments=("segment_id", "size"),
            acoustic_groups=("acoustic_group_id", "nunique"), ) .reset_index() .sort_values("class_id")
        .reset_index(drop=True) )

    encoded_class_distribution_df["recording_percentage"] = (
        encoded_class_distribution_df['recordings'] / N_CURATED_RECORDINGS * 100 )

    encoded_class_distribution_df["segment_percentage"] = (
        encoded_class_distribution_df['segments'] / len(encoded_labels) * 100 )

    original_genre_counts = ( label_source_metadata_df['genre'].value_counts().sort_index() )

    encoded_genre_counts = ( encoded_feature_metadata_df['genre'].value_counts().sort_index() )

    encoded_target_counts = np.bincount(encoded_labels, minlength=NUM_CLASSES)

    class_distribution_preserved = ( original_genre_counts.equals(encoded_genre_counts)
        and np.array_equal(encoded_target_counts, encoded_class_distribution_df['segments'].to_numpy()) )

    class_imbalance_ratio = float(encoded_target_counts.max() / encoded_target_counts.min())

    display(encoded_class_distribution_df)

    print(f"Total retained recordings: {N_CURATED_RECORDINGS:,}")
    print(f"Total encoded targets: {len(encoded_labels):,}")
    print(f"Minimum class frequency: {encoded_target_counts.min():,}")
    print(f"Maximum class frequency: {encoded_target_counts.max():,}")
    print(f"Maximum-to-minimum class ratio: {class_imbalance_ratio:.6f}")
    print(f"Class distribution preserved: {class_distribution_preserved}")

    if not class_distribution_preserved:
        raise RuntimeError("Class distribution preservation failed.")

    # 2.10.8. Experimental partition and metadata preservation

    print("\n" + "=" * 75)
    print("EXPERIMENTAL PARTITION LABEL VALIDATION")

    label_partition_summary_rows = []
    label_partition_distribution_rows = []

    for partition_column in label_partition_columns:
        partition_df = encoded_feature_metadata_df
        partition_roles = {"train", "validation", "test"}
        partition_role_valid = ( set(partition_df[partition_column].unique()) == partition_roles )
        partition_sizes_preserved = ( partition_df[partition_column].value_counts().sort_index().equals(
                label_source_metadata_df[partition_column].value_counts().sort_index() ) )
        recording_partition_independence = (
            partition_df.groupby('recording_id')[partition_column].nunique().eq(1).all() )
        acoustic_group_partition_independence = (
            partition_df.groupby('acoustic_group_id')[partition_column].nunique().eq(1).all() )
        partition_class_coverage = True
        partition_label_correspondence = True
        partition_counts = {}
        for role in ["train", "validation", "test"]:
            role_df = partition_df.loc[partition_df[partition_column] == role]
            partition_counts[role] = len(role_df)
            role_class_counts = np.bincount(role_df['class_id'].to_numpy(dtype=np.int64), minlength=NUM_CLASSES)
            partition_class_coverage = ( partition_class_coverage and np.all(role_class_counts > 0) )
            role_expected_labels = encode_genre_labels(role_df['genre'].to_numpy())
            partition_label_correspondence = ( partition_label_correspondence
                and np.array_equal(role_df['class_id'].to_numpy(), role_expected_labels) )
            for class_id, class_count in enumerate(role_class_counts):
                label_partition_distribution_rows.append({ "experimental_partition": partition_column,
                    "partition_role": role, "class_id": class_id, "genre": class_to_genre[class_id],
                    "segments": int(class_count), })
        partition_checks = { "Valid partition roles": partition_role_valid, "Partition sizes preserved":
                partition_sizes_preserved, "Complete class coverage": partition_class_coverage,
            "Correct label correspondence": partition_label_correspondence, "Recording partition independence":
                recording_partition_independence, "Acoustic group partition independence":
                acoustic_group_partition_independence, }
        label_partition_summary_rows.append({ "Experimental partition": partition_column,
            "Train labels": partition_counts["train"], "Validation labels": partition_counts["validation"],
            "Test labels": partition_counts["test"], "Passed checks": sum(partition_checks.values()),
            "Total checks": len(partition_checks), "All checks passed": all(partition_checks.values()), })

    label_partition_validation_df = pd.DataFrame(label_partition_summary_rows)

    label_partition_class_distribution_df = pd.DataFrame(label_partition_distribution_rows)

    display(label_partition_validation_df)

    total_label_partition_checks = int(label_partition_validation_df['Total checks'].sum())

    passed_label_partition_checks = int(label_partition_validation_df['Passed checks'].sum())

    print(f'Passed experimental partition checks: {passed_label_partition_checks}/{total_label_partition_checks}')

    # Confirm that every original metadata column remains unchanged.
    label_metadata_preservation_df = pd.DataFrame([ { "Metadata column": column,
            "Preserved": encoded_feature_metadata_df[column].equals(label_source_metadata_df[column]), }
        for column in label_source_metadata_df.columns ])

    original_label_metadata_preserved = bool(label_metadata_preservation_df['Preserved'].all())

    print( "\nOriginal metadata columns preserved: " f"{label_metadata_preservation_df['Preserved'].sum()}/"
        f"{len(label_metadata_preservation_df)}" )

    print(f'All original metadata preserved: {original_label_metadata_preserved}')

    if not label_partition_validation_df["All checks passed"].all():
        raise RuntimeError('Experimental partition label validation failed.')

    if not original_label_metadata_preserved:
        raise RuntimeError('Original feature metadata was modified.')

    # Visualize class coverage in the benchmark-eligible subset.
    benchmark_label_distribution_df = (
        encoded_feature_metadata_df.loc[encoded_feature_metadata_df['benchmark_eligible'].eq(True)].groupby(["class_id", "genre"])
        .agg( recordings=("recording_id", "nunique"), segments=("segment_id", "size"), ) .reset_index() )

    print("\nBENCHMARK-ELIGIBLE ENCODED CLASS DISTRIBUTION")
    display(benchmark_label_distribution_df)

    # Show class coverage for the independent Protocol B test partition.
    # This is a label integrity summary, not a predictive evaluation.
    independent_test_label_distribution_df = (
        encoded_feature_metadata_df.loc[encoded_feature_metadata_df['protocol_b_partition'] == 'test'].groupby(["class_id", "genre"])
        .agg( recordings=("recording_id", "nunique"), segments=("segment_id", "size"), ) .reset_index() )

    print("\nINDEPENDENT TEST CLASS COVERAGE")
    display(independent_test_label_distribution_df)

    # 2.10.10. Consolidated validation and class mapping serialization

    print("\n" + "=" * 75)
    print("CONSOLIDATED LABEL ENCODING VALIDATION")

    label_consolidated_checks = { "All label encoding input checks passed": all(label_input_checks.values()),
        "All class mapping checks passed": all(label_mapping_checks.values()),
        "All recording and acoustic group checks passed": all(label_consistency_checks.values()),
        "All experimental partition checks passed": label_partition_validation_df["All checks passed"].all(),
        "Expected number of encoded target observations": len(encoded_labels) == N_EXPECTED_SEGMENTS,
        "Correct target array dimensions": encoded_labels.shape == (N_EXPECTED_SEGMENTS,),
        "Correct target numerical representation": encoded_labels.dtype == label_dtype,
        "Target array protected against modification": not encoded_labels.flags.writeable,
        "All expected numerical classes represented":
            np.array_equal(np.unique(encoded_labels), expected_class_ids),
        "Valid minimum numerical class identifier": encoded_labels.min() == 0,
        "Valid maximum numerical class identifier": encoded_labels.max() == NUM_CLASSES - 1,
        "Complete inverse label reconstruction": label_roundtrip_valid, "Exact metadata-to-target correspondence":
            np.array_equal(encoded_feature_metadata_df['class_id'].to_numpy(), encoded_labels),
        "Correct feature-to-target positional correspondence":
            np.array_equal(encoded_feature_metadata_df['feature_index'].to_numpy(), np.arange(len(encoded_labels))),
        "Original descriptive genre labels preserved":
            encoded_feature_metadata_df['genre'].equals(label_source_metadata_df['genre']),
        "Original class distribution preserved": class_distribution_preserved,
        "All original metadata columns preserved": original_label_metadata_preserved,
        "All retained recordings preserved":
            encoded_feature_metadata_df['recording_id'].nunique() == N_CURATED_RECORDINGS,
        "All retained acoustic groups preserved":
            encoded_feature_metadata_df['acoustic_group_id'].nunique() == N_ACOUSTIC_GROUPS,
        "All expected benchmark classes represented": len(benchmark_label_distribution_df) == NUM_CLASSES,
        "All independent test classes represented": len(independent_test_label_distribution_df) == NUM_CLASSES,
        "Original feature dimensions preserved":
            label_encoding_features.shape == (N_EXPECTED_SEGMENTS, *INPUT_SHAPE),
        "Original feature array remains read-only": not label_encoding_features.flags.writeable,
        "Integer target representation configured": LABEL_ENCODING_CONFIG['method'] == 'integer_label_encoding',
        "No one-hot target collection configured": not LABEL_ENCODING_CONFIG["one_hot_encoding"],
        "Compatible multiclass loss configured":
            LABEL_ENCODING_CONFIG['loss_function'] == 'SparseCategoricalCrossentropy', }

    label_consolidated_validation_df = pd.DataFrame( label_consolidated_checks.items(),
        columns=["Validation check", "Passed"], )

    display(label_consolidated_validation_df)

    print(f'Passed consolidated checks: {sum(label_consolidated_checks.values())}/{len(label_consolidated_checks)}')

    if not all(label_consolidated_checks.values()):
        raise RuntimeError('Consolidated label encoding validation failed.')

    print("\nAll consolidated label encoding checks passed.")

    # Serialize the deterministic class mapping.

    class_mapping = { "encoding_method": LABEL_ENCODING_CONFIG["method"], "num_classes": NUM_CLASSES,
        "class_order": LABEL_ENCODING_CONFIG["class_order"],
        "classes": [str(genre) for genre in genre_label_encoder.classes_], "genre_to_class": genre_to_class,
        "class_to_genre": {str(class_id): genre for class_id, genre in class_to_genre.items()},
        "target_dtype": LABEL_ENCODING_CONFIG["target_dtype"],
        "target_column": LABEL_ENCODING_CONFIG["target_column"],
        "loss_function": LABEL_ENCODING_CONFIG["loss_function"],
        "output_activation": LABEL_ENCODING_CONFIG["output_activation"],
        "from_logits": LABEL_ENCODING_CONFIG["from_logits"],
        "one_hot_encoding": LABEL_ENCODING_CONFIG["one_hot_encoding"], }

    # Use a temporary file before replacing the final mapping.
    temporary_class_mapping_path = ( CLASS_MAPPING_PATH.with_suffix(".tmp.json") )

    with open(temporary_class_mapping_path, 'w', encoding='utf-8') as file:
        json.dump(class_mapping, file, indent=4, ensure_ascii=False)

    with open(temporary_class_mapping_path, 'r', encoding='utf-8') as file:
        reloaded_class_mapping = json.load(file)

    serialized_class_mapping_valid = ( reloaded_class_mapping == class_mapping )

    if not serialized_class_mapping_valid:
        raise RuntimeError('Serialized class mapping validation failed.')

    temporary_class_mapping_path.replace(CLASS_MAPPING_PATH)

    # Validate that the JSON mapping can independently reconstruct
    # the complete target collection without the LabelEncoder object.
    json_encoded_labels = (
        encoded_feature_metadata_df['genre'].map(reloaded_class_mapping['genre_to_class']).to_numpy(dtype=label_dtype)
    )

    json_decoded_labels = np.asarray([ reloaded_class_mapping["class_to_genre"][str(class_id)]
        for class_id in encoded_labels ])

    json_forward_mapping_valid = np.array_equal(json_encoded_labels, encoded_labels)

    json_inverse_mapping_valid = np.array_equal(json_decoded_labels, label_source_metadata_df['genre'].to_numpy())

    if not (json_forward_mapping_valid and json_inverse_mapping_valid):
        raise RuntimeError('Independent JSON class mapping reconstruction failed.')

    print("\nCLASS MAPPING SERIALIZATION")
    print(f"Class mapping file: {CLASS_MAPPING_PATH}")
    print(f"Serialized class mapping valid: {serialized_class_mapping_valid}")
    print(f"JSON forward transformation valid: {json_forward_mapping_valid}")
    print(f"JSON inverse transformation valid: {json_inverse_mapping_valid}")

    # Generate and serialize the final label encoding summary.

    label_encoding_elapsed_seconds = ( perf_counter() - label_encoding_start_time )

    label_encoding_summary = { "encoding_method": LABEL_ENCODING_CONFIG["method"],
        "class_order": LABEL_ENCODING_CONFIG["class_order"], "num_classes": NUM_CLASSES,
        "retained_recordings": int(N_CURATED_RECORDINGS), "retained_acoustic_groups": int(N_ACOUSTIC_GROUPS),
        "encoded_target_observations": int(len(encoded_labels)), "target_array_shape": list(encoded_labels.shape),
        "target_dtype": str(encoded_labels.dtype), "target_array_storage_bytes": int(encoded_labels.nbytes),
        "minimum_class_id": int(encoded_labels.min()), "maximum_class_id": int(encoded_labels.max()),
        "minimum_class_frequency": int(encoded_target_counts.min()),
        "maximum_class_frequency": int(encoded_target_counts.max()),
        "class_imbalance_ratio": class_imbalance_ratio,
        "class_distribution_preserved": bool(class_distribution_preserved),
        "complete_label_roundtrip_valid": bool(label_roundtrip_valid),
        "original_metadata_preserved": bool(original_label_metadata_preserved),
        "original_metadata_columns": int(len(label_source_metadata_df.columns)),
        "encoded_metadata_columns": int(len(encoded_feature_metadata_df.columns)),
        "serialized_class_mapping_valid": bool(serialized_class_mapping_valid),
        "json_forward_mapping_valid": bool(json_forward_mapping_valid),
        "json_inverse_mapping_valid": bool(json_inverse_mapping_valid), "one_hot_encoding_applied": False,
        "class_weighting_applied": False, "data_balancing_applied": False,
        "target_array_serialization_deferred": True, "encoded_metadata_serialization_deferred": True,
        "input_checks_passed": int(sum(label_input_checks.values())),
        "input_checks_total": len(label_input_checks),
        "mapping_checks_passed": int(sum(label_mapping_checks.values())),
        "mapping_checks_total": len(label_mapping_checks),
        "consistency_checks_passed": int(sum(label_consistency_checks.values())),
        "consistency_checks_total": len(label_consistency_checks), "experimental_partition_checks_passed":
            passed_label_partition_checks, "experimental_partition_checks_total": total_label_partition_checks,
        "consolidated_checks_passed": int(sum(label_consolidated_checks.values())), "consolidated_checks_total":
            len(label_consolidated_checks), "elapsed_seconds": float(label_encoding_elapsed_seconds), }

    with open(LABEL_ENCODING_SUMMARY_PATH, 'w', encoding='utf-8') as file:
        json.dump(label_encoding_summary, file, indent=4, ensure_ascii=False)

    with open(LABEL_ENCODING_SUMMARY_PATH, 'r', encoding='utf-8') as file:
        reloaded_label_encoding_summary = json.load(file)

    serialized_label_summary_valid = ( reloaded_label_encoding_summary == label_encoding_summary )

    if not serialized_label_summary_valid:
        raise RuntimeError('Serialized label encoding summary validation failed.')

    print("\n" + "=" * 75)
    print("FINAL LABEL ENCODING SUMMARY")

    display(pd.DataFrame(label_encoding_summary.items(), columns=['Metric', 'Value']))

    print("\n" + "=" * 75)
    print("FINAL LABEL ENCODING STATUS")

    print(f"Class mapping: {CLASS_MAPPING_PATH}")
    print(f"Label encoding summary: {LABEL_ENCODING_SUMMARY_PATH}")
    print(f"Serialized summary valid: {serialized_label_summary_valid}")
    print(f"Final target shape: {encoded_labels.shape}")
    print(f"Final target dtype: {encoded_labels.dtype}")
    print(f"Total elapsed time: {perf_counter() - label_encoding_start_time:.2f} seconds")

    print("\nNo original audio files were modified.")
    print("No original Log-Mel feature values were modified.")
    print("No original feature metadata files were modified.")
    print("No experimental partition assignments were modified.")
    print("No one-hot encoded target collection was generated.")
    print("No class weighting or data balancing was applied.")

    print('\nEncoded targets and updated metadata remain available for final dataset validation and serialization.')

    print("\nLabel encoding completed successfully.")

    # ---- Source notebook code cell 46 ----
    print("\n[Preprocessing stage 46]", flush=True)
    # 2.11. DATASET VALIDATION

    # 2.11.2. VALIDATION CONFIGURATION

    dataset_validation_start = perf_counter()

    print("INTEGRATED DATASET VALIDATION")

    # 2.11.2.1. Define integrated validation configuration

    DATASET_VALIDATION_CONFIG = { "batch_size": 64, "dynamic_range_tolerance_db": 1e-4,
        "logarithmic_floor_tolerance_db": 1e-4, "constant_spectrogram_tolerance": 1e-8,
        "reconstruction_absolute_tolerance": 1e-4, "reconstruction_relative_tolerance": 1e-6,
        "reconstruction_segments_per_genre": 3, "random_seed": RANDOM_SEED, "expected_recordings": 963,
        "expected_acoustic_groups": 958, "expected_segments": 9630, "expected_num_classes": 10,
        "expected_feature_dtype": "float32", "expected_target_dtype": "int32",
        "fit_normalization_parameters": False, "modify_original_features": False,
        "modify_experimental_partitions": False, }

    validation_config_df = pd.DataFrame(DATASET_VALIDATION_CONFIG.items(), columns=['Parameter', 'Value'])

    print("\nDATASET VALIDATION CONFIGURATION")
    display(validation_config_df)

    # 2.11.2.2. Initialize validation containers

    integrated_validation_results = []
    dataset_validation_diagnostics = []

    def register_dataset_check( category, description, passed, details="", mandatory=True, ):
        """
        Register a dataset validation result.

        Mandatory checks determine whether the dataset satisfies the
        predefined integrity requirements.

        Diagnostic checks identify findings that require interpretation
        without automatically modifying or excluding observations.
        """
        integrated_validation_results.append({ "Category": category, "Validation check": description,
            "Passed": bool(passed), "Mandatory": bool(mandatory), "Details": str(details), })

    def display_dataset_validation_category(category):
        """
        Display the validation results associated with one category.
        """
        results_df = pd.DataFrame(integrated_validation_results)
        category_df = results_df.loc[results_df['Category'] == category].reset_index(drop=True)
        display(category_df[['Validation check', 'Passed', 'Mandatory', 'Details']])
        mandatory_df = category_df.loc[category_df['Mandatory']]
        passed_checks = int(mandatory_df["Passed"].sum())
        total_checks = len(mandatory_df)
        print(f'Passed mandatory checks: {passed_checks}/{total_checks}')
        return category_df

    def require_dataset_validation_category(category):
        """
        Stop execution if a mandatory validation check fails.
        """
        results_df = pd.DataFrame(integrated_validation_results)
        failed_df = results_df.loc[
            (results_df['Category'] == category) & results_df['Mandatory'] & ~results_df['Passed'] ]
        if not failed_df.empty:
            display(failed_df)
            raise RuntimeError(f'Mandatory dataset validation failed: {category}')

    # 2.11.2.3. Open the existing feature collection

    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f'Expected feature file not found: {FEATURES_PATH}')

    validation_features = np.load(FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    validation_targets = encoded_labels

    validation_metadata_df = ( encoded_feature_metadata_df.copy() )

    expected_n_features = ( DATASET_VALIDATION_CONFIG["expected_segments"] )

    expected_feature_shape = ( expected_n_features, *INPUT_SHAPE, )

    expected_target_shape = ( expected_n_features, )

    print("\nVALIDATION DATA SOURCES")

    print(f"Feature file: {FEATURES_PATH}")
    print(f"Feature array shape: {validation_features.shape}")
    print(f"Feature array dtype: {validation_features.dtype}")
    print(f"Target array shape: {validation_targets.shape}")
    print(f"Target array dtype: {validation_targets.dtype}")
    print(f"Metadata shape: {validation_metadata_df.shape}")

    # 2.11.3. DATASET STRUCTURAL VALIDATION

    print("\n" + "=" * 75)
    print("DATASET STRUCTURAL VALIDATION")

    # 2.11.3.1. Validate feature collection structure

    category = "Structural integrity"

    register_dataset_check(category, 'Feature collection is nonempty', validation_features.size > 0)

    register_dataset_check(category, 'Feature collection has four dimensions', validation_features.ndim == 4)

    register_dataset_check( category, "Correct complete feature array dimensions",
        validation_features.shape == expected_feature_shape, validation_features.shape, )

    register_dataset_check( category, "Correct individual feature dimensions",
        validation_features.shape[1:] == INPUT_SHAPE, validation_features.shape[1:], )

    register_dataset_check( category, "Correct feature numerical representation",
        validation_features.dtype == np.dtype("float32"), validation_features.dtype, )

    register_dataset_check( category, "Feature collection is memory-mapped",
        isinstance(validation_features, np.memmap), )

    register_dataset_check(category, 'Feature collection is read-only', not validation_features.flags.writeable)

    # 2.11.3.2. Validate target collection structure

    register_dataset_check(category, 'Target collection is nonempty', validation_targets.size > 0)

    register_dataset_check(category, 'Target collection has one dimension', validation_targets.ndim == 1)

    register_dataset_check( category, "Correct target array dimensions",
        validation_targets.shape == expected_target_shape, validation_targets.shape, )

    register_dataset_check( category, "Correct target numerical representation",
        validation_targets.dtype == np.dtype("int32"), validation_targets.dtype, )

    register_dataset_check(category, 'Target collection is read-only', not validation_targets.flags.writeable)

    register_dataset_check( category, "Feature and target observation counts match",
        len(validation_features) == len(validation_targets), )

    register_dataset_check( category, "All numerical target identifiers are valid",
        np.all((validation_targets >= 0) & (validation_targets < NUM_CLASSES)), )

    register_dataset_check( category, "All expected numerical classes represented",
        np.array_equal(np.unique(validation_targets), np.arange(NUM_CLASSES)), )

    # 2.11.3.3. Validate essential metadata columns

    required_validation_metadata_columns = [ "feature_index", "segment_index", "segment_id", "recording_id",
        "waveform_index", "genre", "class_id", "acoustic_group_id", "protocol_a_fold", "protocol_b_partition",
        "protocol_b_development_fold", "fallback_partition", "benchmark_eligible", ]

    required_validation_metadata_columns += [f'protocol_a_run_{run}' for run in range(1, 6)]

    required_validation_metadata_columns += [f'protocol_b_run_{run}' for run in range(1, 6)]

    missing_validation_columns = sorted(
        set(required_validation_metadata_columns) - set(validation_metadata_df.columns) )

    register_dataset_check( category, "All essential metadata columns available", not missing_validation_columns,
        missing_validation_columns, )

    register_dataset_check( category, "Metadata observation count matches feature count",
        len(validation_metadata_df) == len(validation_features), )

    register_dataset_check( category, "Metadata observation count matches target count",
        len(validation_metadata_df) == len(validation_targets), )

    register_dataset_check(category, 'Metadata column names are unique', validation_metadata_df.columns.is_unique)

    # Stop before accessing essential columns if any are missing.

    require_dataset_validation_category(category)

    # 2.11.3.4. Validate metadata identifiers and ordering

    essential_missing_values = int(validation_metadata_df[required_validation_metadata_columns].isna().sum().sum())

    register_dataset_check( category, "No missing essential metadata values", essential_missing_values == 0,
        essential_missing_values, )

    register_dataset_check( category, "Feature indices have an integer representation",
        pd.api.types.is_integer_dtype(validation_metadata_df['feature_index']), )

    register_dataset_check( category, "Segment indices have an integer representation",
        pd.api.types.is_integer_dtype(validation_metadata_df['segment_index']), )

    register_dataset_check( category, "Feature indices are unique",
        validation_metadata_df["feature_index"].is_unique, )

    register_dataset_check( category, "Segment indices are unique",
        validation_metadata_df["segment_index"].is_unique, )

    register_dataset_check( category, "Segment identifiers are unique",
        validation_metadata_df["segment_id"].is_unique, )

    register_dataset_check( category, "Feature indices are continuous and correctly ordered",
        np.array_equal(validation_metadata_df['feature_index'].to_numpy(), np.arange(expected_n_features)), )

    register_dataset_check( category, "Feature and segment indices correspond exactly", np.array_equal(
            validation_metadata_df["feature_index"].to_numpy(),
            validation_metadata_df["segment_index"].to_numpy(), ), )

    register_dataset_check( category, "Expected number of retained recordings",
        validation_metadata_df['recording_id'].nunique() == DATASET_VALIDATION_CONFIG['expected_recordings'],
        validation_metadata_df["recording_id"].nunique(), )

    register_dataset_check( category, "Expected number of retained acoustic groups",
        validation_metadata_df["acoustic_group_id"].nunique()
        == DATASET_VALIDATION_CONFIG["expected_acoustic_groups"],
        validation_metadata_df["acoustic_group_id"].nunique(), )

    register_dataset_check( category, "Expected musical genre vocabulary",
        set(validation_metadata_df['genre']) == set(genre_to_class), )

    register_dataset_check( category, "Expected number of musical genre classes",
        NUM_CLASSES == DATASET_VALIDATION_CONFIG['expected_num_classes'], )

    structural_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print("\nDataset structural validation completed successfully.")

    # 2.11.4. NUMERICAL FEATURE INTEGRITY

    print("\n" + "=" * 75)
    print("COMPLETE NUMERICAL FEATURE INTEGRITY")

    # 2.11.4.1. Define numerical integrity thresholds

    numerical_validation_start = perf_counter()

    validation_batch_size = ( DATASET_VALIDATION_CONFIG["batch_size"] )

    dynamic_range_tolerance = ( DATASET_VALIDATION_CONFIG["dynamic_range_tolerance_db"] )

    logarithmic_floor_tolerance = ( DATASET_VALIDATION_CONFIG['logarithmic_floor_tolerance_db'] )

    constant_spectrogram_tolerance = ( DATASET_VALIDATION_CONFIG['constant_spectrogram_tolerance'] )

    configured_top_db = float(PREPROCESSING_CONFIG['top_db'])

    configured_amin = float(PREPROCESSING_CONFIG['amin'])

    configured_db_reference = float(PREPROCESSING_CONFIG['db_reference'])

    if ( configured_amin <= 0 or configured_db_reference <= 0 or configured_top_db < 0 ):
        raise ValueError('Invalid logarithmic feature extraction configuration.')

    theoretical_logarithmic_floor = (
        10.0 * np.log10(configured_amin) - 10.0 * np.log10(max(configured_amin, configured_db_reference)) )

    expected_total_feature_values = ( expected_n_features * int(np.prod(INPUT_SHAPE)) )

    print("\nNUMERICAL INTEGRITY THRESHOLDS")

    print(f"Batch size: {validation_batch_size}")
    print(f"Configured dynamic range: {configured_top_db} dB")

    print(f'Theoretical logarithmic floor: {theoretical_logarithmic_floor:.6f} dB')

    print(f'Dynamic range tolerance: {dynamic_range_tolerance:.1e} dB')

    print(f'Expected numerical feature values: {expected_total_feature_values:,}')

    # 2.11.4.2. Initialize numerical integrity counters

    numerical_feature_counts = { "inspected_features": 0, "inspected_feature_values": 0, "nan_values": 0,
        "positive_infinity_values": 0, "negative_infinity_values": 0, "nonfinite_values": 0,
        "nonfinite_features": 0, "constant_features": 0, "dynamic_range_violations": 0,
        "logarithmic_floor_violations": 0, }

    numerical_anomaly_records = []

    # The complete dataset is inspected exclusively for technical
    # integrity. No dataset-wide mean or standard deviation is fitted.

    # 2.11.4.3. Inspect the complete feature collection in batches

    for batch_start in progress_bar( range(0, expected_n_features, validation_batch_size),
        desc="Validating complete Log-Mel feature collection", ):
        batch_end = min(batch_start + validation_batch_size, expected_n_features)
        feature_batch = validation_features[batch_start:batch_end]
        flattened_batch = feature_batch.reshape(len(feature_batch), -1)
        finite_mask = np.isfinite(flattened_batch)
        finite_feature_mask = np.all(finite_mask, axis=1)
        numerical_feature_counts["inspected_features"] += ( len(feature_batch) )
        numerical_feature_counts['inspected_feature_values'] += feature_batch.size
        numerical_feature_counts["nan_values"] += int(np.isnan(flattened_batch).sum())
        numerical_feature_counts['positive_infinity_values'] += int(np.isposinf(flattened_batch).sum())
        numerical_feature_counts['negative_infinity_values'] += int(np.isneginf(flattened_batch).sum())
        numerical_feature_counts["nonfinite_values"] += int((~finite_mask).sum())
        numerical_feature_counts["nonfinite_features"] += int((~finite_feature_mask).sum())

        # Record non-finite observations explicitly.
        for local_index in np.flatnonzero(~finite_feature_mask):
            numerical_anomaly_records.append({ "feature_index": ( batch_start + int(local_index) ),
                "anomaly_type": "nonfinite_feature", "observed_value": None, })

        # Dynamic range calculations are restricted to finite
        # spectrograms to avoid invalid numerical reductions.
        valid_local_indices = np.flatnonzero(finite_feature_mask)
        if len(valid_local_indices) == 0:
            continue
        finite_batch = flattened_batch[valid_local_indices]
        feature_minima = np.min(finite_batch, axis=1).astype(np.float64)
        feature_maxima = np.max(finite_batch, axis=1).astype(np.float64)
        feature_dynamic_ranges = ( feature_maxima - feature_minima )
        constant_mask = ( feature_dynamic_ranges <= constant_spectrogram_tolerance )
        dynamic_range_violation_mask = ( feature_dynamic_ranges > configured_top_db + dynamic_range_tolerance )
        logarithmic_floor_violation_mask = (
            feature_minima < theoretical_logarithmic_floor - logarithmic_floor_tolerance )
        numerical_feature_counts["constant_features"] += int(constant_mask.sum())
        numerical_feature_counts['dynamic_range_violations'] += int(dynamic_range_violation_mask.sum())
        numerical_feature_counts['logarithmic_floor_violations'] += int(logarithmic_floor_violation_mask.sum())
        anomaly_definitions = [ ( "constant_spectrogram", constant_mask, feature_dynamic_ranges, ), (
                "dynamic_range_violation", dynamic_range_violation_mask, feature_dynamic_ranges, ), (
                "logarithmic_floor_violation", logarithmic_floor_violation_mask, feature_minima, ), ]
        for ( anomaly_type, anomaly_mask, observed_values, ) in anomaly_definitions:
            for finite_index in np.flatnonzero(anomaly_mask):
                original_local_index = ( valid_local_indices[finite_index] )
                numerical_anomaly_records.append({ "feature_index": ( batch_start + int(original_local_index) ),
                    "anomaly_type": anomaly_type, "observed_value": float(observed_values[finite_index]), })

    # 2.11.4.4. Consolidate numerical inspection results

    numerical_validation_seconds = ( perf_counter() - numerical_validation_start )

    numerical_integrity_summary = { **numerical_feature_counts, "expected_feature_observations": (
            expected_n_features ), "expected_feature_values": ( expected_total_feature_values ),
        "configured_dynamic_range_db": ( configured_top_db ), "theoretical_logarithmic_floor_db": (
            theoretical_logarithmic_floor ), "inspection_seconds": ( numerical_validation_seconds ), }

    numerical_integrity_summary_df = pd.DataFrame(numerical_integrity_summary.items(), columns=['Metric', 'Value'])

    numerical_anomalies_df = pd.DataFrame( numerical_anomaly_records,
        columns=['feature_index', 'anomaly_type', 'observed_value'], )

    if not numerical_anomalies_df.empty:
        numerical_anomalies_df = ( numerical_anomalies_df.merge(
                validation_metadata_df[['feature_index', 'segment_id', 'recording_id', 'genre']],
                on="feature_index", how="left", validate="many_to_one", ) )

    print("\nNUMERICAL INTEGRITY SUMMARY")

    display(numerical_integrity_summary_df)

    print("\nNUMERICAL ANOMALY REPORT")

    if numerical_anomalies_df.empty:
        print("No numerical feature anomalies detected.")

    else:
        display(numerical_anomalies_df.head(30))
        print(f'Total reported anomaly entries: {len(numerical_anomalies_df):,}')

    # 2.11.4.5. Validate complete numerical integrity

    category = "Numerical integrity"

    register_dataset_check( category, "All feature observations inspected",
        numerical_feature_counts['inspected_features'] == expected_n_features, )

    register_dataset_check( category, "All individual feature values inspected",
        numerical_feature_counts['inspected_feature_values'] == expected_total_feature_values, )

    register_dataset_check(category, 'No NaN feature values', numerical_feature_counts['nan_values'] == 0)

    register_dataset_check( category, "No positive infinity feature values",
        numerical_feature_counts['positive_infinity_values'] == 0, )

    register_dataset_check( category, "No negative infinity feature values",
        numerical_feature_counts['negative_infinity_values'] == 0, )

    register_dataset_check( category, "No non-finite feature values",
        numerical_feature_counts["nonfinite_values"] == 0, )

    register_dataset_check( category, "No non-finite feature observations",
        numerical_feature_counts["nonfinite_features"] == 0, )

    register_dataset_check( category, "All spectrograms respect configured dynamic range",
        numerical_feature_counts['dynamic_range_violations'] == 0, )

    register_dataset_check( category, "All spectrograms respect logarithmic power floor",
        numerical_feature_counts['logarithmic_floor_violations'] == 0, )

    register_dataset_check( category, "No constant spectrogram representations detected",
        numerical_feature_counts["constant_features"] == 0, ( f"Constant features: "
            f"{numerical_feature_counts['constant_features']}" ), mandatory=False, )

    register_dataset_check( category, "Original feature array remains read-only",
        not validation_features.flags.writeable, )

    numerical_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    if numerical_feature_counts["constant_features"] > 0:
        dataset_validation_diagnostics.append({ "category": "Numerical integrity",
            "finding": "Constant spectrogram representations", "affected_features": (
                numerical_feature_counts["constant_features"] ), "automatic_exclusion_applied": False, })
        print('\nDiagnostic finding: constant spectrograms require interpretation.')

    print("\nNumerical feature inspection completed.")

    print(f'Numerical inspection time: {numerical_validation_seconds:.4f} seconds')

    # 2.11.5. FEATURE-TO-TARGET ALIGNMENT

    print("\n" + "=" * 75)
    print("FEATURE-TO-TARGET ALIGNMENT")

    # 2.11.5.1. Reconstruct expected numerical targets

    reconstructed_target_series = ( validation_metadata_df['genre'].map(genre_to_class) )

    if reconstructed_target_series.isna().any():
        raise ValueError('Unknown descriptive genre encountered during target reconstruction.')

    reconstructed_targets = ( reconstructed_target_series.to_numpy(dtype=np.int32) )

    metadata_targets = ( validation_metadata_df["class_id"].to_numpy() )

    target_mismatch_mask = ( reconstructed_targets != validation_targets )

    metadata_target_mismatch_mask = ( metadata_targets != validation_targets )

    target_mismatch_count = int(target_mismatch_mask.sum())

    metadata_target_mismatch_count = int(metadata_target_mismatch_mask.sum())

    # 2.11.5.2. Reconstruct descriptive musical genre labels

    reconstructed_descriptive_labels = np.array(
        [class_to_genre[int(class_id)] for class_id in validation_targets], dtype=object, )

    original_descriptive_labels = ( validation_metadata_df['genre'].to_numpy(dtype=object) )

    descriptive_mismatch_count = int(
        np.count_nonzero(reconstructed_descriptive_labels != original_descriptive_labels) )

    # 2.11.5.3. Validate class distributions

    target_class_counts = np.bincount(validation_targets, minlength=NUM_CLASSES)

    metadata_class_counts = (
        validation_metadata_df['class_id'].value_counts().reindex(range(NUM_CLASSES), fill_value=0).to_numpy() )

    reconstructed_class_counts = np.bincount(reconstructed_targets, minlength=NUM_CLASSES)

    target_alignment_class_distribution_df = pd.DataFrame({ "class_id": np.arange(NUM_CLASSES),
        "genre": [class_to_genre[class_id] for class_id in range(NUM_CLASSES)],
        "encoded_targets": target_class_counts, "metadata_targets": metadata_class_counts,
        "reconstructed_targets": ( reconstructed_class_counts ), })

    target_alignment_class_distribution_df['counts_match'] = ( (
            target_alignment_class_distribution_df['encoded_targets']
            == target_alignment_class_distribution_df['metadata_targets'] ) & (
            target_alignment_class_distribution_df['encoded_targets']
            == target_alignment_class_distribution_df['reconstructed_targets'] ) )

    print("\nTARGET ALIGNMENT CLASS DISTRIBUTION")

    display(target_alignment_class_distribution_df)

    # 2.11.5.4. Report alignment diagnostics

    target_alignment_summary = { "feature_observations": len(validation_features),
        "encoded_targets": len(validation_targets), "metadata_observations": len(validation_metadata_df),
        "reconstructed_targets": len(reconstructed_targets), "target_mismatches": target_mismatch_count,
        "metadata_target_mismatches": ( metadata_target_mismatch_count ), "descriptive_label_mismatches": (
            descriptive_mismatch_count ),
        "matching_class_distributions": bool(target_alignment_class_distribution_df['counts_match'].all()), }

    target_alignment_summary_df = pd.DataFrame(target_alignment_summary.items(), columns=['Metric', 'Value'])

    print("\nTARGET ALIGNMENT SUMMARY")

    display(target_alignment_summary_df)

    # 2.11.5.5. Validate feature-to-target correspondence

    category = "Feature-to-target alignment"

    register_dataset_check( category, "Expected number of reconstructed targets",
        len(reconstructed_targets) == expected_n_features, )

    register_dataset_check( category, "Correct reconstructed target numerical representation",
        reconstructed_targets.dtype == np.dtype("int32"), )

    register_dataset_check( category, "Reconstructed targets match original encoded targets",
        target_mismatch_count == 0, target_mismatch_count, )

    register_dataset_check( category, "Metadata class identifiers have integer representation",
        pd.api.types.is_integer_dtype(validation_metadata_df['class_id']), )

    register_dataset_check( category, "Metadata targets match original encoded targets",
        metadata_target_mismatch_count == 0, metadata_target_mismatch_count, )

    register_dataset_check( category, "Inverse mapping reconstructs all descriptive labels",
        descriptive_mismatch_count == 0, descriptive_mismatch_count, )

    register_dataset_check( category, "Encoded and metadata class distributions match",
        np.array_equal(target_class_counts, metadata_class_counts), )

    register_dataset_check( category, "Encoded and reconstructed class distributions match",
        np.array_equal(target_class_counts, reconstructed_class_counts), )

    register_dataset_check( category, "All expected classes have positive representation",
        np.all(target_class_counts > 0), )

    register_dataset_check(category, 'Target collection remains read-only', not validation_targets.flags.writeable)

    target_alignment_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print("\nFeature-to-target alignment validated successfully.")

    # INTERMEDIATE INTEGRATED VALIDATION STATUS

    print("\n" + "=" * 75)
    print("INTERMEDIATE INTEGRATED VALIDATION STATUS")

    intermediate_dataset_validation_df = pd.DataFrame(integrated_validation_results)

    intermediate_validation_summary_df = (
        intermediate_dataset_validation_df.groupby(['Category', 'Mandatory'], sort=False).agg(
            passed_checks=("Passed", "sum"), total_checks=("Passed", "size"), ) .reset_index() )

    intermediate_validation_summary_df['all_checks_passed'] = (
        intermediate_validation_summary_df['passed_checks'] == intermediate_validation_summary_df['total_checks']
    )

    display(intermediate_validation_summary_df)

    mandatory_intermediate_checks = (
        intermediate_dataset_validation_df.loc[intermediate_dataset_validation_df['Mandatory']] )

    print( "\nTotal mandatory checks passed: " f"{mandatory_intermediate_checks['Passed'].sum()}/"
        f"{len(mandatory_intermediate_checks)}" )

    print(f'Elapsed validation time: {perf_counter() - dataset_validation_start:.4f} seconds')

    print("\nNo original audio files were modified.")
    print("No original feature values were modified.")
    print("No original target values were modified.")
    print("No experimental partition assignments were modified.")
    print("No normalization parameters were fitted.")
    print("No predictive models were trained.")

    print('\nStructural, numerical, and target alignment validation completed successfully.')

    # ---- Source notebook code cell 47 ----
    print("\n[Preprocessing stage 47]", flush=True)
    # 2.11.6. RECORDING AND SEGMENT INTEGRITY

    recording_partition_validation_start = perf_counter()

    print("\n" + "=" * 75)
    print("RECORDING AND SEGMENT INTEGRITY")

    # Allow this cell to be executed again without duplicating its validation
    # results in the consolidated validation report.

    current_validation_categories = { "Recording and segment integrity", "Acoustic group integrity",
        "Experimental partition integrity", }

    integrated_validation_results[:] = [ result for result in integrated_validation_results
        if result["Category"] not in current_validation_categories ]

    # 2.11.6.1. Define authoritative recording and partition metadata

    category = "Recording and segment integrity"

    authoritative_recordings_df = ( partition_manifest_df.copy() )

    authoritative_audio_df = ( audio_preprocessing_df.copy() )

    validation_protocol_a_columns = [f'protocol_a_run_{run}' for run in range(1, 6)]

    validation_protocol_b_columns = [f'protocol_b_run_{run}' for run in range(1, 6)]

    validation_partition_columns = (
        validation_protocol_a_columns + validation_protocol_b_columns + ['fallback_partition'] )

    recording_reference_columns = [ "recording_id", "genre", "acoustic_group_id", "redundancy_component_id",
        "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold", "benchmark_eligible",
    ] + validation_partition_columns

    segment_boundary_columns = ['start_sample', 'end_sample']

    required_recording_segment_columns = ( recording_reference_columns + segment_boundary_columns
        + ['feature_index', 'segment_index', 'segment_id', 'waveform_index', 'class_id'] )

    missing_recording_reference_columns = sorted(
        set(recording_reference_columns) - set(authoritative_recordings_df.columns) )

    missing_segment_validation_columns = sorted(
        set(required_recording_segment_columns) - set(validation_metadata_df.columns) )

    missing_audio_reference_columns = sorted(
        {'recording_id', 'waveform_index', 'processed_n_samples', 'padded_samples'}
        - set(authoritative_audio_df.columns) )

    register_dataset_check( category, "Complete authoritative recording metadata",
        not missing_recording_reference_columns, missing_recording_reference_columns, )

    register_dataset_check( category, "Complete recording and segment validation metadata",
        not missing_segment_validation_columns, missing_segment_validation_columns, )

    register_dataset_check( category, "Complete authoritative audio metadata",
        not missing_audio_reference_columns, missing_audio_reference_columns, )

    register_dataset_check( category, "Unique authoritative recording identifiers",
        authoritative_recordings_df["recording_id"].is_unique, )

    register_dataset_check( category, "Unique authoritative audio recording identifiers",
        authoritative_audio_df["recording_id"].is_unique, )

    require_dataset_validation_category(category)

    # 2.11.6.2. Validate retained recording membership

    authoritative_recording_ids = set(authoritative_recordings_df['recording_id'])

    feature_recording_ids = set(validation_metadata_df['recording_id'])

    audio_recording_ids = set(authoritative_audio_df['recording_id'])

    missing_retained_recordings = sorted(authoritative_recording_ids - feature_recording_ids)

    unexpected_feature_recordings = sorted(feature_recording_ids - authoritative_recording_ids)

    register_dataset_check( category, "Expected number of authoritative recordings",
        len(authoritative_recordings_df) == DATASET_VALIDATION_CONFIG['expected_recordings'],
        len(authoritative_recordings_df), )

    register_dataset_check( category, "All authoritative recordings represented in features",
        not missing_retained_recordings, missing_retained_recordings, )

    register_dataset_check( category, "No unexpected recordings represented in features",
        not unexpected_feature_recordings, unexpected_feature_recordings, )

    register_dataset_check( category, "Audio and feature recording membership match",
        audio_recording_ids == feature_recording_ids, )

    register_dataset_check( category, "All authoritative recordings retained for modeling",
        authoritative_recordings_df['retained_for_modeling'].eq(True).all(), )

    # 2.11.6.3. Verify that excluded recordings are absent

    excluded_recording_ids = set(
        complete_recording_manifest_df.loc[~complete_recording_manifest_df['retained_for_modeling'], 'recording_id']
    )

    excluded_recordings_in_features = sorted(excluded_recording_ids & feature_recording_ids)

    register_dataset_check( category, "No excluded recordings represented in feature collection",
        not excluded_recordings_in_features, excluded_recordings_in_features, )

    recording_membership_summary = { "authoritative_retained_recordings": ( len(authoritative_recording_ids) ),
        "feature_recordings": ( len(feature_recording_ids) ), "standardized_audio_recordings": (
            len(audio_recording_ids) ), "excluded_recordings": ( len(excluded_recording_ids) ),
        "missing_retained_recordings": ( len(missing_retained_recordings) ), "unexpected_feature_recordings": (
            len(unexpected_feature_recordings) ), "excluded_recordings_in_features": (
            len(excluded_recordings_in_features) ), }

    recording_membership_summary_df = pd.DataFrame( recording_membership_summary.items(),
        columns=["Metric", "Value"], )

    print("\nRECORDING MEMBERSHIP SUMMARY")

    display(recording_membership_summary_df)

    require_dataset_validation_category(category)

    # 2.11.6.4. Compare segment metadata with the authoritative recording manifest

    recording_reference_index = ( authoritative_recordings_df.set_index('recording_id') )

    recording_metadata_comparison_records = []

    for column in recording_reference_columns:
        if column == "recording_id":
            continue
        expected_values = ( validation_metadata_df['recording_id'].map(recording_reference_index[column]) )
        observed_values = ( validation_metadata_df[column] )

        # Compare values directly rather than converting numerical
        # identifiers to strings. Integer and floating-point
        # representations of the same fold identifier must not
        # generate artificial mismatches.
        matching_values = ( observed_values.eq(expected_values).fillna(False) )
        mismatch_count = int((~matching_values).sum())
        recording_metadata_comparison_records.append({ "metadata_column": column,
            "compared_segments": len(observed_values), "mismatches": mismatch_count,
            "all_values_match": mismatch_count == 0, })

    recording_metadata_comparison_df = pd.DataFrame(recording_metadata_comparison_records)

    print("\nAUTHORITATIVE RECORDING METADATA COMPARISON")

    display(recording_metadata_comparison_df)

    register_dataset_check( category, "All recording metadata match authoritative manifest",
        recording_metadata_comparison_df['all_values_match'].all(), (
            f"{recording_metadata_comparison_df['all_values_match'].sum()}/"
            f"{len(recording_metadata_comparison_df)} columns" ), )

    # 2.11.6.5. Validate waveform index correspondence

    audio_reference_index = ( authoritative_audio_df.set_index('recording_id') )

    expected_waveform_indices = (
        validation_metadata_df['recording_id'].map(audio_reference_index['waveform_index']) )

    waveform_index_mismatches = int((validation_metadata_df['waveform_index'] != expected_waveform_indices).sum())

    register_dataset_check( category, "All waveform indices match authoritative audio metadata",
        waveform_index_mismatches == 0, waveform_index_mismatches, )

    register_dataset_check( category, "Waveform indices have integer representation",
        pd.api.types.is_integer_dtype(validation_metadata_df['waveform_index']), )

    register_dataset_check( category, "All waveform indices are within valid boundaries",
        validation_metadata_df['waveform_index'].between(0, len(authoritative_audio_df) - 1).all(), )

    register_dataset_check( category, "Unique waveform index per authoritative recording",
        authoritative_audio_df["waveform_index"].is_unique, )

    register_dataset_check( category, "Authoritative waveform indices are continuous", np.array_equal(
            np.sort(authoritative_audio_df['waveform_index'].to_numpy()), np.arange(len(authoritative_audio_df)),
        ), )

    # 2.11.6.6. Validate individual segment boundaries

    segment_starts = ( validation_metadata_df["start_sample"].to_numpy() )

    segment_ends = ( validation_metadata_df["end_sample"].to_numpy() )

    observed_segment_lengths = ( segment_ends - segment_starts )

    register_dataset_check( category, "Segment starting samples have integer representation",
        pd.api.types.is_integer_dtype(validation_metadata_df['start_sample']), )

    register_dataset_check( category, "Segment ending samples have integer representation",
        pd.api.types.is_integer_dtype(validation_metadata_df['end_sample']), )

    register_dataset_check(category, 'All segment starting samples are non-negative', np.all(segment_starts >= 0))

    register_dataset_check( category, "All segment ending samples are within recording boundaries",
        np.all(segment_ends <= RECORDING_SAMPLES), )

    register_dataset_check( category, "All segment ending samples exceed starting samples",
        np.all(segment_ends > segment_starts), )

    register_dataset_check( category, "All segments contain the expected number of samples",
        np.all(observed_segment_lengths == SEGMENT_SAMPLES), f"{SEGMENT_SAMPLES:,} samples", )

    register_dataset_check( category, "All standardized recordings contain expected samples",
        authoritative_audio_df['processed_n_samples'].eq(RECORDING_SAMPLES).all(), )

    require_dataset_validation_category(category)

    # 2.11.6.7. Validate complete segment coverage for every recording

    expected_segment_starts = ( np.arange(SEGMENTS_PER_RECORDING) * SEGMENT_STEP )

    expected_segment_ends = ( expected_segment_starts + SEGMENT_SAMPLES )

    recording_segment_validation_records = []

    for recording_id, recording_segments in ( validation_metadata_df.groupby('recording_id', sort=True) ):
        ordered_segments = ( recording_segments.sort_values('start_sample') )
        starts = ( ordered_segments['start_sample'].to_numpy(dtype=np.int64) )
        ends = ( ordered_segments['end_sample'].to_numpy(dtype=np.int64) )

        # A positive boundary difference represents a gap.
        # A negative boundary difference represents an overlap.
        consecutive_boundary_differences = ( starts[1:] - ends[:-1] )
        expected_segment_ids = [f'{recording_id}::segment_{index:02d}' for index in range(SEGMENTS_PER_RECORDING)]
        recording_segment_validation_records.append({ "recording_id": recording_id,
            "genre": ordered_segments["genre"].iloc[0], "segments": len(ordered_segments),
            "expected_segment_count": ( len(ordered_segments) == SEGMENTS_PER_RECORDING ),
            "correct_start_positions": ( np.array_equal(starts, expected_segment_starts) ),
            "correct_end_positions": ( np.array_equal(ends, expected_segment_ends) ),
            "correct_segment_identifiers": ( ordered_segments['segment_id'].tolist() == expected_segment_ids ),
            "first_segment_starts_at_zero": ( starts[0] == 0 ), "last_segment_ends_at_recording_boundary": (
                ends[-1] == RECORDING_SAMPLES ),
            "gap_samples": int(np.maximum(consecutive_boundary_differences, 0).sum()),
            "overlap_samples": int(np.maximum(-consecutive_boundary_differences, 0).sum()),
            "total_segment_samples": int((ends - starts).sum()), "single_genre": (
                ordered_segments["genre"].nunique() == 1 ), "single_class_id": (
                ordered_segments["class_id"].nunique() == 1 ), "single_waveform_index": (
                ordered_segments['waveform_index'].nunique() == 1 ), "single_acoustic_group": (
                ordered_segments['acoustic_group_id'].nunique() == 1 ), })

    recording_segment_validation_df = pd.DataFrame(recording_segment_validation_records)

    recording_segment_boolean_columns = [ "expected_segment_count", "correct_start_positions",
        "correct_end_positions", "correct_segment_identifiers", "first_segment_starts_at_zero",
        "last_segment_ends_at_recording_boundary", "single_genre", "single_class_id", "single_waveform_index",
        "single_acoustic_group", ]

    recording_segment_validation_df['complete_recording_coverage'] = (
        recording_segment_validation_df[recording_segment_boolean_columns].all(axis=1)
        & recording_segment_validation_df['gap_samples'].eq(0)
        & recording_segment_validation_df['overlap_samples'].eq(0)
        & recording_segment_validation_df['total_segment_samples'].eq(RECORDING_SAMPLES) )

    recording_segment_failures_df = (
        recording_segment_validation_df.loc[~recording_segment_validation_df['complete_recording_coverage']].copy()
    )

    print("\nRECORDING SEGMENT COVERAGE PREVIEW")

    display(recording_segment_validation_df.head(10))

    print("\nRECORDING SEGMENT COVERAGE ANOMALIES")

    if recording_segment_failures_df.empty:
        print('No recording-level segment coverage anomalies detected.')

    else:
        display(recording_segment_failures_df)

    # 2.11.6.8. Register complete recording coverage checks

    register_dataset_check( category, "All retained recordings inspected for segment coverage",
        len(recording_segment_validation_df) == DATASET_VALIDATION_CONFIG['expected_recordings'], )

    for column in recording_segment_boolean_columns:
        passed_count = int(recording_segment_validation_df[column].sum())
        register_dataset_check( category, column.replace("_", " ").capitalize(),
            recording_segment_validation_df[column].all(), ( f"{passed_count}/"
                f"{len(recording_segment_validation_df)} recordings" ), )

    total_segment_gap_samples = int(recording_segment_validation_df['gap_samples'].sum())

    total_segment_overlap_samples = int(recording_segment_validation_df['overlap_samples'].sum())

    total_covered_audio_samples = int(recording_segment_validation_df['total_segment_samples'].sum())

    register_dataset_check( category, "No gaps between consecutive segments", total_segment_gap_samples == 0,
        total_segment_gap_samples, )

    register_dataset_check( category, "No overlap between consecutive segments",
        total_segment_overlap_samples == 0, total_segment_overlap_samples, )

    register_dataset_check( category, "Every standardized recording is completely represented",
        recording_segment_validation_df['total_segment_samples'].eq(RECORDING_SAMPLES).all(), )

    register_dataset_check( category, "Correct total number of covered audio samples",
        total_covered_audio_samples == len(authoritative_recordings_df) * RECORDING_SAMPLES,
        total_covered_audio_samples, )

    register_dataset_check( category, "All recordings satisfy complete segment coverage",
        recording_segment_failures_df.empty, len(recording_segment_failures_df), )

    # 2.11.6.9. Independently reconstruct artificial padding coverage

    # Artificial padding was appended to the end of recordings
    # during duration standardization.
    #
    # The intersection between the segment interval and the
    # recording padding interval determines the number of
    # artificially padded samples in each segment.

    recording_padding_samples = (
        validation_metadata_df['recording_id'].map(audio_reference_index['padded_samples']).to_numpy(dtype=np.int64)
    )

    padding_start_samples = ( RECORDING_SAMPLES - recording_padding_samples )

    reconstructed_segment_padding = np.maximum( 0,
        np.minimum(segment_ends, RECORDING_SAMPLES) - np.maximum(segment_starts, padding_start_samples), )

    expected_total_padding_samples = int(authoritative_audio_df['padded_samples'].sum())

    observed_total_padding_samples = int(reconstructed_segment_padding.sum())

    padding_affected_segments = int(np.count_nonzero(reconstructed_segment_padding > 0))

    padding_affected_recordings = (
        validation_metadata_df.loc[reconstructed_segment_padding > 0, 'recording_id'].nunique() )

    padding_only_in_final_segments = bool(
        np.all(segment_ends[reconstructed_segment_padding > 0] == RECORDING_SAMPLES) )

    register_dataset_check( category, "Reconstructed segment padding matches recording padding",
        observed_total_padding_samples == expected_total_padding_samples, observed_total_padding_samples, )

    register_dataset_check( category, "Artificial padding occurs only in final segments",
        padding_only_in_final_segments, )

    register_dataset_check( category, "Artificial padding does not exceed segment length",
        np.all(reconstructed_segment_padding <= SEGMENT_SAMPLES), )

    register_dataset_check( category, "All padded recordings represented in padded segments",
        padding_affected_recordings == int(authoritative_audio_df['padded_samples'].gt(0).sum()), )

    # Compare reconstructed padding with existing segment
    # metadata if an explicit padding column is available.

    padding_metadata_candidates = [ "padded_samples_in_segment", "segment_padded_samples",
        "artificial_padding_samples", "segment_padding_samples", ]

    available_padding_metadata_columns = [ column for column in padding_metadata_candidates
        if column in validation_metadata_df.columns ]

    for column in available_padding_metadata_columns:
        padding_metadata_mismatches = int(
            np.count_nonzero(validation_metadata_df[column].to_numpy() != reconstructed_segment_padding) )
        register_dataset_check( category, f"Reconstructed padding matches {column}",
            padding_metadata_mismatches == 0, padding_metadata_mismatches, )

    segment_padding_summary = { "padded_recordings": ( padding_affected_recordings ),
        "padding_affected_segments": ( padding_affected_segments ), "total_recording_padding_samples": (
            expected_total_padding_samples ), "reconstructed_segment_padding_samples": (
            observed_total_padding_samples ), "total_padding_seconds": (
            observed_total_padding_samples / SAMPLE_RATE ),
        "maximum_padding_samples_per_segment": int(reconstructed_segment_padding.max()),
        "maximum_segment_padding_percentage": float(reconstructed_segment_padding.max() / SEGMENT_SAMPLES * 100),
        "padding_only_in_final_segments": ( padding_only_in_final_segments ),
        "explicit_padding_metadata_columns_compared": ( len(available_padding_metadata_columns) ), }

    segment_padding_summary_df = pd.DataFrame(segment_padding_summary.items(), columns=['Metric', 'Value'])

    print("\nARTIFICIAL PADDING COVERAGE SUMMARY")

    display(segment_padding_summary_df)

    # 2.11.6.10. Consolidate recording and segment integrity

    recording_segment_integrity_summary = { "validated_recordings": ( len(recording_segment_validation_df) ),
        "validated_segments": ( len(validation_metadata_df) ), "expected_segments_per_recording": (
            SEGMENTS_PER_RECORDING ), "samples_per_segment": ( SEGMENT_SAMPLES ), "total_covered_audio_samples": (
            total_covered_audio_samples ), "total_covered_audio_seconds": (
            total_covered_audio_samples / SAMPLE_RATE ), "total_covered_audio_hours": (
            total_covered_audio_samples / SAMPLE_RATE / 3600 ), "total_gap_samples": ( total_segment_gap_samples
        ), "total_overlap_samples": ( total_segment_overlap_samples ),
        "recording_metadata_mismatches": int(recording_metadata_comparison_df['mismatches'].sum()),
        "waveform_index_mismatches": ( waveform_index_mismatches ), "recordings_with_invalid_segment_coverage": (
            len(recording_segment_failures_df) ), }

    recording_segment_integrity_summary_df = pd.DataFrame( recording_segment_integrity_summary.items(),
        columns=["Metric", "Value"], )

    print("\nRECORDING AND SEGMENT INTEGRITY SUMMARY")

    display(recording_segment_integrity_summary_df)

    recording_segment_integrity_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print('\nRecording and segment integrity validated successfully.')

    # 2.11.7. ACOUSTIC GROUP INTEGRITY

    print("\n" + "=" * 75)
    print("ACOUSTIC GROUP INTEGRITY")

    category = "Acoustic group integrity"

    # 2.11.7.1. Validate acoustic group membership

    authoritative_acoustic_group_ids = set(authoritative_recordings_df['acoustic_group_id'])

    feature_acoustic_group_ids = set(validation_metadata_df['acoustic_group_id'])

    register_dataset_check( category, "Expected number of authoritative acoustic groups",
        len(authoritative_acoustic_group_ids) == DATASET_VALIDATION_CONFIG['expected_acoustic_groups'], )

    register_dataset_check( category, "All authoritative acoustic groups represented",
        feature_acoustic_group_ids == authoritative_acoustic_group_ids, )

    register_dataset_check( category, "No missing acoustic group identifiers",
        validation_metadata_df['acoustic_group_id'].notna().all(), )

    register_dataset_check( category, "Single acoustic group per retained recording",
        validation_metadata_df.groupby('recording_id')['acoustic_group_id'].nunique().eq(1).all(), )

    register_dataset_check( category, "Acoustic group identifiers match authoritative manifest",
        recording_metadata_comparison_df.loc[
            recording_metadata_comparison_df['metadata_column'].eq('acoustic_group_id'), "all_values_match",
        ].all(), )

    # 2.11.7.2. Construct acoustic group integrity summary

    integrated_acoustic_group_summary_df = ( validation_metadata_df.groupby('acoustic_group_id', sort=True).agg(
            recordings=("recording_id", "nunique"), segments=("segment_id", "nunique"),
            descriptive_genres=("genre", "nunique"), numerical_classes=("class_id", "nunique"),
            genre=("genre", "first"), class_id=("class_id", "first"), ) .reset_index() )

    integrated_acoustic_group_summary_df['expected_segments'] = (
        integrated_acoustic_group_summary_df['recordings'] * SEGMENTS_PER_RECORDING )

    integrated_acoustic_group_summary_df['valid_segment_count'] = (
        integrated_acoustic_group_summary_df['segments']
        == integrated_acoustic_group_summary_df['expected_segments'] )

    integrated_acoustic_group_summary_df['consistent_genre'] = (
        integrated_acoustic_group_summary_df['descriptive_genres'].eq(1) )

    integrated_acoustic_group_summary_df['consistent_class'] = (
        integrated_acoustic_group_summary_df['numerical_classes'].eq(1) )

    integrated_acoustic_group_summary_df['group_integrity_valid'] = (
        integrated_acoustic_group_summary_df[['valid_segment_count', 'consistent_genre', 'consistent_class']].all(axis=1)
    )

    # 2.11.7.3. Inspect retained multi-recording acoustic groups

    integrated_multi_recording_groups_df = (
        integrated_acoustic_group_summary_df.loc[integrated_acoustic_group_summary_df['recordings'].gt(1)].copy()
    )

    multi_group_recording_membership_df = ( validation_metadata_df.loc[
            validation_metadata_df['acoustic_group_id'].isin(
                integrated_multi_recording_groups_df['acoustic_group_id'] ),
            ['acoustic_group_id', 'recording_id', 'genre', 'class_id'], ] .drop_duplicates() .sort_values(
            ['acoustic_group_id', 'recording_id'] ) .reset_index(drop=True) )

    print("\nRETAINED MULTI-RECORDING ACOUSTIC GROUPS")

    display(integrated_multi_recording_groups_df)

    print("\nMULTI-RECORDING GROUP MEMBERSHIP")

    display(multi_group_recording_membership_df)

    # 2.11.7.4. Validate acoustic group consistency

    register_dataset_check( category, "All retained acoustic groups inspected",
        len(integrated_acoustic_group_summary_df) == DATASET_VALIDATION_CONFIG['expected_acoustic_groups'], )

    register_dataset_check( category, "Single descriptive genre per acoustic group",
        integrated_acoustic_group_summary_df['consistent_genre'].all(), )

    register_dataset_check( category, "Single numerical class per acoustic group",
        integrated_acoustic_group_summary_df['consistent_class'].all(), )

    register_dataset_check( category, "Correct segment count for every acoustic group",
        integrated_acoustic_group_summary_df['valid_segment_count'].all(), )

    register_dataset_check( category, "All retained recordings represented in acoustic groups",
        integrated_acoustic_group_summary_df['recordings'].sum() == DATASET_VALIDATION_CONFIG['expected_recordings'],
    )

    register_dataset_check( category, "All retained segments represented in acoustic groups",
        integrated_acoustic_group_summary_df['segments'].sum() == expected_n_features, )

    register_dataset_check( category, "All acoustic groups satisfy integrity requirements",
        integrated_acoustic_group_summary_df['group_integrity_valid'].all(), )

    acoustic_group_integrity_summary = { "retained_acoustic_groups": ( len(integrated_acoustic_group_summary_df)
        ), "singleton_acoustic_groups": int(integrated_acoustic_group_summary_df['recordings'].eq(1).sum()),
        "multi_recording_acoustic_groups": ( len(integrated_multi_recording_groups_df) ),
        "recordings_in_multi_recording_groups": int(integrated_multi_recording_groups_df['recordings'].sum()),
        "segments_in_multi_recording_groups": int(integrated_multi_recording_groups_df['segments'].sum()),
        "maximum_recordings_per_acoustic_group": int(integrated_acoustic_group_summary_df['recordings'].max()),
        "inconsistent_genre_groups": int((~integrated_acoustic_group_summary_df['consistent_genre']).sum()),
        "inconsistent_class_groups": int((~integrated_acoustic_group_summary_df['consistent_class']).sum()), }

    acoustic_group_integrity_summary_df = pd.DataFrame( acoustic_group_integrity_summary.items(),
        columns=["Metric", "Value"], )

    print("\nACOUSTIC GROUP INTEGRITY SUMMARY")

    display(acoustic_group_integrity_summary_df)

    acoustic_group_integrity_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print('\nAcoustic group integrity validated successfully.')

    # 2.11.8. EXPERIMENTAL PARTITION INTEGRITY

    print("\n" + "=" * 75)
    print("EXPERIMENTAL PARTITION INTEGRITY")

    category = "Experimental partition integrity"

    expected_partition_roles = {'train', 'validation', 'test'}

    # 2.11.8.1. Define reusable experimental partition validation

    def audit_experimental_partition( metadata_df, partition_column, expected_classes, ):
        """
        Independently audit one experimental configuration.

        Recording and acoustic group intersections are inspected
        explicitly between every pair of experimental roles.

        The function does not modify the supplied metadata.
        """
        observed_roles = set(metadata_df[partition_column].dropna())
        role_metadata = { role: metadata_df.loc[metadata_df[partition_column].eq(role)] for role in ( "train",
                "validation", "test", ) }
        recording_sets = {role: set(role_df['recording_id']) for role, role_df in role_metadata.items()}
        group_sets = {role: set(role_df['acoustic_group_id']) for role, role_df in role_metadata.items()}
        feature_sets = {role: set(role_df['feature_index']) for role, role_df in role_metadata.items()}
        role_pairs = list(combinations(['train', 'validation', 'test'], 2))
        overlap_records = []
        for role_a, role_b in role_pairs:
            overlapping_recordings = ( recording_sets[role_a] & recording_sets[role_b] )
            overlapping_groups = ( group_sets[role_a] & group_sets[role_b] )
            overlapping_features = ( feature_sets[role_a] & feature_sets[role_b] )
            overlap_records.append({ "experimental_partition": ( partition_column ), "role_a": role_a,
                "role_b": role_b, "overlapping_recordings": ( len(overlapping_recordings) ),
                "overlapping_acoustic_groups": ( len(overlapping_groups) ), "overlapping_features": (
                    len(overlapping_features) ), "overlapping_recording_ids": sorted(overlapping_recordings),
                "overlapping_acoustic_group_ids": sorted(overlapping_groups), })
        overlap_df = pd.DataFrame(overlap_records)
        partition_checks = { "Expected experimental roles": ( observed_roles == expected_partition_roles ),
            "No missing experimental roles": ( metadata_df[partition_column].notna().all() ),
            "All experimental roles are nonempty": ( all((len(role_df) > 0 for role_df in role_metadata.values()))
            ), "Complete feature coverage": (
                set.union(*feature_sets.values()) == set(metadata_df['feature_index']) ),
            "Complete recording coverage": (
                set.union(*recording_sets.values()) == set(metadata_df['recording_id']) ),
            "Complete acoustic group coverage": (
                set.union(*group_sets.values()) == set(metadata_df['acoustic_group_id']) ),
            "No feature overlap between roles": ( overlap_df['overlapping_features'].eq(0).all() ),
            "No recording overlap between roles": ( overlap_df['overlapping_recordings'].eq(0).all() ),
            "No acoustic group overlap between roles": ( overlap_df['overlapping_acoustic_groups'].eq(0).all() ),
            "Single experimental role per recording": (
                metadata_df.groupby('recording_id')[partition_column].nunique().eq(1).all() ),
            "Single experimental role per acoustic group": (
                metadata_df.groupby('acoustic_group_id')[partition_column].nunique().eq(1).all() ),
            "All classes represented in training": ( set(role_metadata['train']['class_id']) == expected_classes
            ), "All classes represented in validation": (
                set(role_metadata['validation']['class_id']) == expected_classes ),
            "All classes represented in testing": ( set(role_metadata['test']['class_id']) == expected_classes ),
            "Correct segment count per partition recording": ( all(
                    len(role_metadata[role]) == len(recording_sets[role]) * SEGMENTS_PER_RECORDING
                    for role in role_metadata ) ), "Partition feature counts sum to complete dataset": (
                sum((len(role_df) for role_df in role_metadata.values())) == len(metadata_df) ), }
        partition_summary = { "experimental_partition": ( partition_column ), "train_recordings": (
                len(recording_sets["train"]) ), "validation_recordings": ( len(recording_sets["validation"]) ),
            "test_recordings": ( len(recording_sets["test"]) ), "train_acoustic_groups": (
                len(group_sets["train"]) ), "validation_acoustic_groups": ( len(group_sets["validation"]) ),
            "test_acoustic_groups": ( len(group_sets["test"]) ), "train_segments": ( len(feature_sets["train"]) ),
            "validation_segments": ( len(feature_sets["validation"]) ), "test_segments": (
                len(feature_sets["test"]) ),
            "recording_overlap_count": int(overlap_df['overlapping_recordings'].sum()),
            "acoustic_group_overlap_count": int(overlap_df['overlapping_acoustic_groups'].sum()),
            "feature_overlap_count": int(overlap_df['overlapping_features'].sum()),
            "passed_checks": int(sum((bool(value) for value in partition_checks.values()))), "total_checks": (
                len(partition_checks) ), "all_checks_passed": bool(all(partition_checks.values())), }
        return ( partition_checks, partition_summary, overlap_df, )

    # 2.11.8.2. Audit all candidate experimental configurations

    expected_numerical_classes = set(range(NUM_CLASSES))

    integrated_partition_summary_records = []
    integrated_partition_check_records = []
    integrated_partition_overlap_tables = []

    for partition_column in ( validation_partition_columns ):
        ( partition_checks, partition_summary, partition_overlap_df, ) = audit_experimental_partition(
            metadata_df=validation_metadata_df, partition_column=partition_column,
            expected_classes=expected_numerical_classes, )
        integrated_partition_summary_records.append(partition_summary)
        integrated_partition_overlap_tables.append(partition_overlap_df)
        for check_name, passed in ( partition_checks.items() ):
            integrated_partition_check_records.append({ "experimental_partition": ( partition_column ),
                "validation_check": check_name, "passed": bool(passed), })
        register_dataset_check( category, f"{partition_column}: complete partition integrity",
            partition_summary["all_checks_passed"], ( f"{partition_summary['passed_checks']}/"
                f"{partition_summary['total_checks']} checks" ), )

    integrated_partition_summary_df = pd.DataFrame(integrated_partition_summary_records)

    integrated_partition_checks_df = pd.DataFrame(integrated_partition_check_records)

    integrated_partition_overlap_df = pd.concat(integrated_partition_overlap_tables, ignore_index=True)

    print("\nCOMPLETE EXPERIMENTAL PARTITION SUMMARY")

    display(integrated_partition_summary_df)

    print("\nPAIRWISE EXPERIMENTAL ROLE OVERLAP SUMMARY")

    display( integrated_partition_overlap_df[ [ "experimental_partition", "role_a", "role_b",
                "overlapping_recordings", "overlapping_acoustic_groups", "overlapping_features", ] ] )

    failed_partition_checks_df = ( integrated_partition_checks_df.loc[~integrated_partition_checks_df['passed']] )

    if not failed_partition_checks_df.empty:
        print("\nFAILED EXPERIMENTAL PARTITION CHECKS")
        display(failed_partition_checks_df)

    print( "\nPassed individual partition checks: " f"{integrated_partition_checks_df['passed'].sum()}/"
        f"{len(integrated_partition_checks_df)}" )

    require_dataset_validation_category(category)

    # 2.11.8.3. Validate Protocol A fold and role consistency

    protocol_a_roles = ( validation_metadata_df[validation_protocol_a_columns] )

    protocol_a_fold_values = ( validation_metadata_df['protocol_a_fold'].to_numpy() )

    protocol_a_train_counts = ( protocol_a_roles.eq("train").sum(axis=1) )

    protocol_a_validation_counts = ( protocol_a_roles.eq("validation").sum(axis=1) )

    protocol_a_test_counts = ( protocol_a_roles.eq("test").sum(axis=1) )

    register_dataset_check( category, "Protocol A contains exactly five fold identifiers",
        set(protocol_a_fold_values) == set(range(1, 6)), )

    register_dataset_check( category, "Protocol A fold membership consistent within recordings",
        validation_metadata_df.groupby('recording_id')['protocol_a_fold'].nunique().eq(1).all(), )

    register_dataset_check( category, "Protocol A fold membership consistent within acoustic groups",
        validation_metadata_df.groupby('acoustic_group_id')['protocol_a_fold'].nunique().eq(1).all(), )

    register_dataset_check( category, "Protocol A observations appear three times in training",
        protocol_a_train_counts.eq(3).all(), )

    register_dataset_check( category, "Protocol A observations appear once in validation",
        protocol_a_validation_counts.eq(1).all(), )

    register_dataset_check( category, "Protocol A observations appear once in testing",
        protocol_a_test_counts.eq(1).all(), )

    protocol_a_fold_role_records = []

    for run in range(1, 6):
        test_fold = run
        validation_fold = run % 5 + 1
        expected_roles = np.where( protocol_a_fold_values == test_fold, "test",
            np.where(protocol_a_fold_values == validation_fold, 'validation', 'train'), )
        observed_roles = ( validation_metadata_df[f'protocol_a_run_{run}'].to_numpy() )
        role_mismatches = int(np.count_nonzero(expected_roles != observed_roles))
        protocol_a_fold_role_records.append({ "run": run, "test_fold": test_fold,
            "validation_fold": validation_fold, "role_mismatches": role_mismatches,
            "all_roles_match": role_mismatches == 0, })

    protocol_a_fold_role_validation_df = pd.DataFrame(protocol_a_fold_role_records)

    print("\nPROTOCOL A FOLD-TO-ROLE CONSISTENCY")

    display(protocol_a_fold_role_validation_df)

    register_dataset_check( category, "Protocol A roles match the cyclic fold assignment",
        protocol_a_fold_role_validation_df['all_roles_match'].all(), )

    # 2.11.8.4. Validate Protocol B independent test membership

    protocol_b_development_mask = ( validation_metadata_df['protocol_b_partition'].eq('development') )

    protocol_b_independent_test_mask = ( validation_metadata_df['protocol_b_partition'].eq('test') )

    protocol_b_development_df = ( validation_metadata_df.loc[protocol_b_development_mask] )

    protocol_b_independent_test_df = ( validation_metadata_df.loc[protocol_b_independent_test_mask] )

    register_dataset_check( category, "Protocol B contains only development and test membership",
        set(validation_metadata_df['protocol_b_partition']) == {'development', 'test'}, )

    register_dataset_check( category, "Protocol B expected development recording count",
        protocol_b_development_df['recording_id'].nunique() == 824, )

    register_dataset_check( category, "Protocol B expected independent test recording count",
        protocol_b_independent_test_df['recording_id'].nunique() == 139, )

    register_dataset_check( category, "Protocol B expected development segment count",
        len(protocol_b_development_df) == 8240, )

    register_dataset_check( category, "Protocol B expected independent test segment count",
        len(protocol_b_independent_test_df) == 1390, )

    register_dataset_check( category, "Protocol B development and test recordings are disjoint",
        set(protocol_b_development_df['recording_id']).isdisjoint(protocol_b_independent_test_df['recording_id']),
    )

    register_dataset_check( category, "Protocol B development and test acoustic groups are disjoint",
        set(protocol_b_development_df['acoustic_group_id']).isdisjoint(
            protocol_b_independent_test_df["acoustic_group_id"] ), )

    register_dataset_check( category, "Protocol B development folds contain identifiers one to five",
        set(protocol_b_development_df['protocol_b_development_fold']) == set(range(1, 6)), )

    register_dataset_check( category, "Protocol B independent test observations use fold zero",
        protocol_b_independent_test_df['protocol_b_development_fold'].eq(0).all(), )

    register_dataset_check( category, "Protocol B fold membership consistent within acoustic groups",
        validation_metadata_df.groupby('acoustic_group_id')['protocol_b_development_fold'].nunique().eq(1).all(),
    )

    # 2.11.8.5. Validate Protocol B role frequencies

    protocol_b_development_roles = ( protocol_b_development_df[validation_protocol_b_columns] )

    protocol_b_independent_test_roles = ( protocol_b_independent_test_df[validation_protocol_b_columns] )

    register_dataset_check( category, "Protocol B development observations train four times",
        protocol_b_development_roles.eq('train').sum(axis=1).eq(4).all(), )

    register_dataset_check( category, "Protocol B development observations validate once",
        protocol_b_development_roles.eq('validation').sum(axis=1).eq(1).all(), )

    register_dataset_check( category, "Protocol B development observations never enter testing",
        protocol_b_development_roles.eq('test').sum(axis=1).eq(0).all(), )

    register_dataset_check( category, "Protocol B independent test membership remains fixed",
        protocol_b_independent_test_roles.eq('test').all().all(), )

    protocol_b_fold_role_records = []

    protocol_b_fold_values = ( validation_metadata_df['protocol_b_development_fold'].to_numpy() )

    for run in range(1, 6):
        expected_roles = np.where( protocol_b_independent_test_mask.to_numpy(), "test",
            np.where(protocol_b_fold_values == run, 'validation', 'train'), )
        observed_roles = ( validation_metadata_df[f'protocol_b_run_{run}'].to_numpy() )
        role_mismatches = int(np.count_nonzero(expected_roles != observed_roles))
        protocol_b_fold_role_records.append({ "run": run, "validation_fold": run, "independent_test_fold": 0,
            "role_mismatches": role_mismatches, "all_roles_match": role_mismatches == 0, })

    protocol_b_fold_role_validation_df = pd.DataFrame(protocol_b_fold_role_records)

    print("\nPROTOCOL B FOLD-TO-ROLE CONSISTENCY")

    display(protocol_b_fold_role_validation_df)

    register_dataset_check( category, "Protocol B roles match development fold assignments",
        protocol_b_fold_role_validation_df['all_roles_match'].all(), )

    # 2.11.8.6. Validate fallback partition and shared independent test

    fallback_test_df = ( validation_metadata_df.loc[validation_metadata_df['fallback_partition'].eq('test')] )

    fallback_recording_counts = ( validation_metadata_df.groupby('fallback_partition')['recording_id'].nunique() )

    fallback_segment_counts = ( validation_metadata_df['fallback_partition'].value_counts() )

    expected_fallback_recording_counts = {'train': 686, 'validation': 138, 'test': 139}

    expected_fallback_segment_counts = {'train': 6860, 'validation': 1380, 'test': 1390}

    register_dataset_check( category, "Fallback expected recording partition sizes",
        fallback_recording_counts.to_dict() == expected_fallback_recording_counts, )

    register_dataset_check( category, "Fallback expected segment partition sizes",
        fallback_segment_counts.to_dict() == expected_fallback_segment_counts, )

    register_dataset_check( category, "Protocol B and fallback test recordings are identical",
        set(protocol_b_independent_test_df['recording_id']) == set(fallback_test_df['recording_id']), )

    register_dataset_check( category, "Protocol B and fallback test acoustic groups are identical",
        set(protocol_b_independent_test_df['acoustic_group_id']) == set(fallback_test_df['acoustic_group_id']), )

    register_dataset_check( category, "Protocol B and fallback test features are identical",
        set(protocol_b_independent_test_df['feature_index']) == set(fallback_test_df['feature_index']), )

    # 2.11.8.7. Validate benchmark subset membership

    benchmark_validation_mask = ( validation_metadata_df['benchmark_eligible'].eq(True) )

    benchmark_validation_df = ( validation_metadata_df.loc[benchmark_validation_mask] )

    expected_benchmark_mask = ( validation_metadata_df['protocol_a_run_1'].eq('train')
        & validation_metadata_df['protocol_b_run_1'].eq('train')
        & validation_metadata_df['fallback_partition'].eq('train') )

    benchmark_recording_count = ( benchmark_validation_df['recording_id'].nunique() )

    benchmark_acoustic_group_count = ( benchmark_validation_df['acoustic_group_id'].nunique() )

    benchmark_feature_count = ( len(benchmark_validation_df) )

    benchmark_test_recording_overlap = (
        set(benchmark_validation_df['recording_id']) & set(protocol_b_independent_test_df['recording_id']) )

    benchmark_test_group_overlap = (
        set(benchmark_validation_df['acoustic_group_id']) & set(protocol_b_independent_test_df['acoustic_group_id'])
    )

    benchmark_test_feature_overlap = (
        set(benchmark_validation_df['feature_index']) & set(protocol_b_independent_test_df['feature_index']) )

    register_dataset_check( category, "Benchmark expected recording count", benchmark_recording_count == 315,
        benchmark_recording_count, )

    register_dataset_check( category, "Benchmark expected acoustic group count",
        benchmark_acoustic_group_count == 312, benchmark_acoustic_group_count, )

    register_dataset_check( category, "Benchmark expected segment count", benchmark_feature_count == 3150,
        benchmark_feature_count, )

    register_dataset_check( category, "Benchmark represents all expected classes",
        set(benchmark_validation_df['class_id']) == expected_numerical_classes, )

    register_dataset_check( category, "Benchmark matches intersection of initial training roles",
        np.array_equal(benchmark_validation_mask.to_numpy(), expected_benchmark_mask.to_numpy()), )

    register_dataset_check( category, "Benchmark membership consistent within recordings",
        validation_metadata_df.groupby('recording_id')['benchmark_eligible'].nunique().eq(1).all(), )

    register_dataset_check( category, "Benchmark membership consistent within acoustic groups",
        validation_metadata_df.groupby('acoustic_group_id')['benchmark_eligible'].nunique().eq(1).all(), )

    register_dataset_check( category, "Benchmark and independent test recordings are disjoint",
        not benchmark_test_recording_overlap, len(benchmark_test_recording_overlap), )

    register_dataset_check( category, "Benchmark and independent test acoustic groups are disjoint",
        not benchmark_test_group_overlap, len(benchmark_test_group_overlap), )

    register_dataset_check( category, "Benchmark and independent test features are disjoint",
        not benchmark_test_feature_overlap, len(benchmark_test_feature_overlap), )

    benchmark_partition_integrity_summary = { "benchmark_recordings": ( benchmark_recording_count ),
        "benchmark_acoustic_groups": ( benchmark_acoustic_group_count ), "benchmark_segments": (
            benchmark_feature_count ), "benchmark_classes": ( benchmark_validation_df['class_id'].nunique() ),
        "independent_test_recording_overlap": ( len(benchmark_test_recording_overlap) ),
        "independent_test_acoustic_group_overlap": ( len(benchmark_test_group_overlap) ),
        "independent_test_feature_overlap": ( len(benchmark_test_feature_overlap) ),
        "matches_initial_training_intersection": bool(
            np.array_equal(benchmark_validation_mask.to_numpy(), expected_benchmark_mask.to_numpy()) ), }

    benchmark_partition_integrity_summary_df = pd.DataFrame( benchmark_partition_integrity_summary.items(),
        columns=["Metric", "Value"], )

    print("\nBENCHMARK PARTITION INTEGRITY SUMMARY")

    display(benchmark_partition_integrity_summary_df)

    # 2.11.8.8. Consolidate experimental partition integrity

    register_dataset_check( category, "All individual experimental partition checks passed",
        integrated_partition_checks_df['passed'].all(), ( f"{integrated_partition_checks_df['passed'].sum()}/"
            f"{len(integrated_partition_checks_df)}" ), )

    register_dataset_check( category, "No recording overlap across all audited role pairs",
        integrated_partition_overlap_df['overlapping_recordings'].eq(0).all(), )

    register_dataset_check( category, "No acoustic group overlap across all audited role pairs",
        integrated_partition_overlap_df['overlapping_acoustic_groups'].eq(0).all(), )

    register_dataset_check( category, "No feature overlap across all audited role pairs",
        integrated_partition_overlap_df['overlapping_features'].eq(0).all(), )

    experimental_partition_integrity_summary = { "candidate_experimental_configurations": (
            len(validation_partition_columns) ), "protocol_a_runs": ( len(validation_protocol_a_columns) ),
        "protocol_b_runs": ( len(validation_protocol_b_columns) ), "fallback_configurations": 1,
        "audited_experimental_role_pairs": ( len(integrated_partition_overlap_df) ),
        "individual_partition_checks_passed": int(integrated_partition_checks_df['passed'].sum()),
        "individual_partition_checks_total": ( len(integrated_partition_checks_df) ),
        "total_recording_overlap_occurrences": int(integrated_partition_overlap_df['overlapping_recordings'].sum()),
        "total_acoustic_group_overlap_occurrences": int(
            integrated_partition_overlap_df['overlapping_acoustic_groups'].sum() ),
        "total_feature_overlap_occurrences": int(integrated_partition_overlap_df['overlapping_features'].sum()),
        "protocol_b_development_recordings": ( protocol_b_development_df['recording_id'].nunique() ),
        "protocol_b_development_segments": ( len(protocol_b_development_df) ), "independent_test_recordings": (
            protocol_b_independent_test_df['recording_id'].nunique() ), "independent_test_acoustic_groups": (
            protocol_b_independent_test_df['acoustic_group_id'].nunique() ), "independent_test_segments": (
            len(protocol_b_independent_test_df) ),
        "protocol_a_fold_role_mismatches": int(protocol_a_fold_role_validation_df['role_mismatches'].sum()),
        "protocol_b_fold_role_mismatches": int(protocol_b_fold_role_validation_df['role_mismatches'].sum()), }

    experimental_partition_integrity_summary_df = pd.DataFrame( experimental_partition_integrity_summary.items(),
        columns=["Metric", "Value"], )

    print("\nEXPERIMENTAL PARTITION INTEGRITY SUMMARY")

    display(experimental_partition_integrity_summary_df)

    experimental_partition_integrity_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print('\nExperimental partition integrity validated successfully.')

    # INTERMEDIATE INTEGRATED DATASET VALIDATION STATUS

    print("\n" + "=" * 75)
    print("INTERMEDIATE INTEGRATED DATASET VALIDATION STATUS")

    intermediate_dataset_validation_df = pd.DataFrame(integrated_validation_results)

    intermediate_validation_summary_df = (
        intermediate_dataset_validation_df.groupby(['Category', 'Mandatory'], sort=False).agg(
            passed_checks=("Passed", "sum"), total_checks=("Passed", "size"), ) .reset_index() )

    intermediate_validation_summary_df['all_checks_passed'] = (
        intermediate_validation_summary_df['passed_checks'] == intermediate_validation_summary_df['total_checks']
    )

    display(intermediate_validation_summary_df)

    mandatory_intermediate_checks = (
        intermediate_dataset_validation_df.loc[intermediate_dataset_validation_df['Mandatory']] )

    recording_partition_validation_seconds = ( perf_counter() - recording_partition_validation_start )

    print( "\nTotal mandatory checks passed: " f"{mandatory_intermediate_checks['Passed'].sum()}/"
        f"{len(mandatory_intermediate_checks)}" )

    print( "Individual experimental partition checks passed: "
        f"{integrated_partition_checks_df['passed'].sum()}/" f"{len(integrated_partition_checks_df)}" )

    print(f'Current cell execution time: {recording_partition_validation_seconds:.4f} seconds')

    print("\nNo original audio files were modified.")
    print("No original feature values were modified.")
    print("No original target values were modified.")
    print("No recording or acoustic group assignments were modified.")
    print("No experimental partition assignments were modified.")
    print("No normalization parameters were fitted.")
    print("No predictive models were trained.")

    print( "\nRecording, segment, acoustic group, and " "experimental partition integrity validation "
        "completed successfully." )

    # ---- Source notebook code cell 48 ----
    print("\n[Preprocessing stage 48]", flush=True)
    # 2.11.9. PREPROCESSING CONFIGURATION CONSISTENCY

    final_validation_start = perf_counter()

    print("\n" + "=" * 75)
    print("PREPROCESSING CONFIGURATION CONSISTENCY")

    # 2.11.9.1. Prepare reproducible validation categories

    # Remove results generated by previous executions of this cell.
    # Results from the preceding validation cells remain unchanged.

    final_validation_categories = { "Configuration consistency", "Feature extraction reproducibility",
        "File integrity", }

    integrated_validation_results[:] = [ result for result in integrated_validation_results
        if result["Category"] not in final_validation_categories ]

    category = "Configuration consistency"

    config = PREPROCESSING_CONFIG

    # Open the stored feature and waveform collections in read-only mode.

    reconstruction_features = np.load(FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    reconstruction_audio = np.load(PREPROCESSED_AUDIO_PATH, mmap_mode='r', allow_pickle=False)

    # 2.11.9.2. Independently derive preprocessing dimensions

    reconstructed_recording_samples = int(round(config['sample_rate'] * config['recording_duration']))

    reconstructed_segment_samples = int(round(config['sample_rate'] * config['segment_duration']))

    reconstructed_segment_step = int(round(reconstructed_segment_samples * (1 - config['segment_overlap'])))

    reconstructed_segments_per_recording = (
        1 + (reconstructed_recording_samples - reconstructed_segment_samples) // reconstructed_segment_step )

    reconstructed_stft_padding = ( config['n_fft'] // 2 if config['center'] else 0 )

    reconstructed_frequency_bins = ( config["n_fft"] // 2 + 1 )

    reconstructed_time_frames = ( 1
        + (reconstructed_segment_samples + 2 * reconstructed_stft_padding - config['n_fft']) // config['hop_length']
    )

    reconstructed_input_shape = ( config["n_mels"], reconstructed_time_frames, config["input_channels"], )

    reconstructed_dataset_shape = ( len(validation_metadata_df), *reconstructed_input_shape, )

    configuration_comparison_records = [ { "parameter": "recording_samples",
            "configured_value": RECORDING_SAMPLES, "reconstructed_value": reconstructed_recording_samples, }, {
            "parameter": "segment_samples", "configured_value": SEGMENT_SAMPLES,
            "reconstructed_value": reconstructed_segment_samples, }, { "parameter": "segment_step",
            "configured_value": SEGMENT_STEP, "reconstructed_value": reconstructed_segment_step, }, {
            "parameter": "segments_per_recording", "configured_value": SEGMENTS_PER_RECORDING,
            "reconstructed_value": reconstructed_segments_per_recording, }, { "parameter": "frequency_bins",
            "configured_value": N_FREQUENCY_BINS, "reconstructed_value": reconstructed_frequency_bins, },
        {'parameter': 'time_frames', 'configured_value': N_FRAMES, 'reconstructed_value': reconstructed_time_frames},
        { "parameter": "input_shape", "configured_value": tuple(INPUT_SHAPE),
            "reconstructed_value": reconstructed_input_shape, }, { "parameter": "dataset_shape",
            "configured_value": tuple(reconstruction_features.shape),
            "reconstructed_value": reconstructed_dataset_shape, }, ]

    configuration_comparison_df = pd.DataFrame(configuration_comparison_records)

    configuration_comparison_df["values_match"] = [ record['configured_value'] == record['reconstructed_value']
        for record in configuration_comparison_records ]

    print("\nINDEPENDENT CONFIGURATION RECONSTRUCTION")

    display(configuration_comparison_df)

    for record in configuration_comparison_records:
        register_dataset_check( category, f"Consistent derived parameter: {record['parameter']}",
            record['configured_value'] == record['reconstructed_value'], str(record["reconstructed_value"]), )

    # 2.11.9.3. Validate signal processing configuration

    signal_configuration_checks = { "Expected audio sample rate": ( config["sample_rate"] == SAMPLE_RATE ),
        "Mono audio configuration": ( config["mono"] is True ), "Positive recording duration": (
            config["recording_duration"] > 0 ), "Valid segment duration": (
            0 < config['segment_duration'] <= config['recording_duration'] ),
        "Non-overlapping audio segmentation": ( config["segment_overlap"] == 0 ), "Valid FFT window length": (
            0 < config['win_length'] <= config['n_fft'] ), "Valid STFT hop length": (
            0 < config['hop_length'] <= config['win_length'] ), "Valid Mel frequency boundaries": (
            0 <= config['fmin'] < config['fmax'] <= config['sample_rate'] / 2 ),
        "Valid number of Mel frequency bands": ( config["n_mels"] > 0 ), "Power spectrogram representation": (
            config["power"] == 2.0 ), "Fixed logarithmic reference": ( config["db_reference"] == 1.0 ),
        "Positive logarithmic power floor": ( config["amin"] > 0 ), "Positive logarithmic dynamic range": (
            config["top_db"] > 0 ), "No waveform amplitude normalization": (
            config["waveform_normalization"] is None ), "No spectrogram resizing": (
            config["spectrogram_resize"] is None ), "No baseline data augmentation": (
            config["data_augmentation"] is False ), "Expected stored feature numerical representation": (
            reconstruction_features.dtype == np.dtype(config['dtype']) ),
        "Expected waveform numerical representation": ( reconstruction_audio.dtype == np.dtype(config['dtype']) ),
        "Expected standardized waveform dimensions": (
            reconstruction_audio.shape == (len(audio_preprocessing_df), RECORDING_SAMPLES) ),
        "Standardized waveform collection is read-only": ( not reconstruction_audio.flags.writeable ),
        "Feature collection is read-only": ( not reconstruction_features.flags.writeable ), }

    for check_name, passed in signal_configuration_checks.items():
        register_dataset_check(category, check_name, passed)

    # 2.11.9.4. Validate the normalization strategy

    # The stored Log-Mel spectrograms must remain unstandardized.
    #
    # Global Z-score statistics will be fitted independently
    # using only the training observations of the selected
    # experimental configuration.
    #
    # Validation and test observations must never contribute
    # to the estimation of normalization parameters.

    normalization_configuration_checks = { "Global Z-score normalization strategy": (
            config['feature_normalization'] == 'global_zscore' ),
        "Normalization fitted using training observations only": (
            config['normalization_fit_scope'] == 'training_only' ), "Positive normalization stability epsilon": (
            config["normalization_epsilon"] > 0 ), "Stored features precede Z-score normalization": (
            config["store_before_zscore"] is True ),
        "Validation configured not to fit normalization parameters": (
            DATASET_VALIDATION_CONFIG['fit_normalization_parameters'] is False ),
        "Validation configured not to modify original features": (
            DATASET_VALIDATION_CONFIG['modify_original_features'] is False ),
        "Validation configured not to modify experimental partitions": (
            DATASET_VALIDATION_CONFIG['modify_experimental_partitions'] is False ), }

    for check_name, passed in normalization_configuration_checks.items():
        register_dataset_check(category, check_name, passed)

    normalization_configuration_summary = { "feature_normalization": config['feature_normalization'],
        "normalization_fit_scope": config['normalization_fit_scope'],
        "normalization_epsilon": config['normalization_epsilon'],
        "store_before_zscore": config['store_before_zscore'],
        "normalization_parameters_fitted_in_current_cell": False,
        "stored_features_modified_in_current_cell": False,
        "selected_experimental_protocol": EVALUATION_CONFIG['selected_protocol'], }

    normalization_configuration_summary_df = pd.DataFrame( normalization_configuration_summary.items(),
        columns=["Parameter", "Value"], )

    print("\nNORMALIZATION CONFIGURATION SUMMARY")

    display(normalization_configuration_summary_df)

    # 2.11.9.5. Inspect explicit segment padding metadata

    # The preceding validation cell independently reconstructed
    # artificial padding from the recording-level metadata.
    #
    # Inspect the actual available column names to identify
    # additional explicit segment-level padding information.

    padding_related_columns = [column for column in validation_metadata_df.columns if 'pad' in column.lower()]

    print("\nAVAILABLE PADDING-RELATED METADATA COLUMNS")

    print(padding_related_columns)

    padding_comparison_records = []

    # Identify explicitly named sample-count columns that refer
    # to individual segments rather than complete recordings.

    explicit_segment_padding_columns = [ column for column in padding_related_columns if (
            "segment" in column.lower() and "sample" in column.lower() and not any( term in column.lower()
                for term in ['percentage', 'fraction', 'ratio', 'start', 'end', 'before', 'after'] ) ) ]

    for column in explicit_segment_padding_columns:
        observed_padding = pd.to_numeric(validation_metadata_df[column], errors='coerce').to_numpy()
        padding_mismatches = int(np.count_nonzero(observed_padding != reconstructed_segment_padding))
        padding_comparison_records.append({ "metadata_column": column, "compared_segments": len(observed_padding),
            "mismatches": padding_mismatches, "all_values_match": padding_mismatches == 0, })

    padding_comparison_df = pd.DataFrame( padding_comparison_records,
        columns=['metadata_column', 'compared_segments', 'mismatches', 'all_values_match'], )

    if not padding_comparison_df.empty:
        print("\nSEGMENT PADDING METADATA COMPARISON")
        display(padding_comparison_df)

    else:
        print('No explicitly identifiable segment-level padding sample-count column was found.')
        print('The independent recording-to-segment padding reconstruction remains available.')

    # Column names alone do not establish their exact semantics.
    # Treat these automatically identified comparisons as
    # diagnostic checks rather than mandatory requirements.

    for record in padding_comparison_records:
        register_dataset_check( category, f"Padding diagnostic: {record['metadata_column']}",
            record["all_values_match"], record["mismatches"], mandatory=False, )

    # 2.11.9.6. Consolidate configuration consistency

    configuration_consistency_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print('\nPreprocessing configuration consistency validated successfully.')

    # 2.11.10. FEATURE EXTRACTION REPRODUCIBILITY

    print("\n" + "=" * 75)
    print("FEATURE EXTRACTION REPRODUCIBILITY")

    category = "Feature extraction reproducibility"

    feature_reconstruction_start = perf_counter()

    # 2.11.10.1. Define reproducible reconstruction settings

    reconstruction_rng = np.random.default_rng(DATASET_VALIDATION_CONFIG['random_seed'])

    reconstruction_segments_per_genre = int(DATASET_VALIDATION_CONFIG['reconstruction_segments_per_genre'])

    reconstruction_atol = float(DATASET_VALIDATION_CONFIG['reconstruction_absolute_tolerance'])

    reconstruction_rtol = float(DATASET_VALIDATION_CONFIG['reconstruction_relative_tolerance'])

    expected_reconstruction_count = ( NUM_CLASSES * reconstruction_segments_per_genre )

    # Restrict reconstruction to the computational benchmark
    # subset, which is disjoint from the independent test set.

    reconstruction_candidates_df = (
        validation_metadata_df.loc[validation_metadata_df['benchmark_eligible'].eq(True)].sort_values("feature_index")
        .copy() )

    reconstruction_selection_records = []

    # 2.11.10.2. Select recordings and segments independently

    # Select different recordings within each genre.
    # Then select one segment from each selected recording.
    #
    # This avoids reconstructing several highly related
    # segments from the same recording.

    for genre in sorted(reconstruction_candidates_df['genre'].unique()):
        genre_candidates_df = ( reconstruction_candidates_df.loc[reconstruction_candidates_df['genre'].eq(genre)]
        )
        available_recording_ids = np.array(sorted(genre_candidates_df['recording_id'].unique()))
        if ( len(available_recording_ids) < reconstruction_segments_per_genre ):
            raise ValueError(f'Insufficient benchmark recordings for genre: {genre}')
        selected_recording_ids = reconstruction_rng.choice( available_recording_ids,
            size=reconstruction_segments_per_genre, replace=False, )
        for recording_id in selected_recording_ids:
            recording_candidates_df = (
                genre_candidates_df.loc[genre_candidates_df['recording_id'].eq(recording_id)].sort_values("feature_index")
            )
            selected_position = int(reconstruction_rng.integers(len(recording_candidates_df)))
            selected_segment = ( recording_candidates_df.iloc[selected_position] )
            reconstruction_selection_records.append(selected_segment.to_dict())

    reconstruction_selection_df = (
        pd.DataFrame(reconstruction_selection_records).sort_values(['genre', 'recording_id', 'feature_index'])
        .reset_index(drop=True) )

    print("\nRECONSTRUCTION SAMPLE SELECTION")

    display( reconstruction_selection_df[
            ['genre', 'recording_id', 'segment_id', 'feature_index', 'waveform_index', 'start_sample', 'end_sample']
        ] )

    reconstruction_class_distribution_df = ( reconstruction_selection_df.groupby('genre').agg(
            selected_segments=("segment_id", "nunique"), selected_recordings=("recording_id", "nunique"),
            selected_acoustic_groups=( "acoustic_group_id", "nunique", ), ) .reset_index() )

    print("\nRECONSTRUCTION CLASS DISTRIBUTION")

    display(reconstruction_class_distribution_df)

    register_dataset_check( category, "Expected number of reconstruction observations",
        len(reconstruction_selection_df) == expected_reconstruction_count, len(reconstruction_selection_df), )

    register_dataset_check( category, "All musical genres represented in reconstruction",
        reconstruction_selection_df['genre'].nunique() == NUM_CLASSES, )

    register_dataset_check( category, "Equal reconstruction segment count per genre",
        reconstruction_class_distribution_df['selected_segments'].eq(reconstruction_segments_per_genre).all(), )

    register_dataset_check( category, "Distinct reconstruction recordings",
        reconstruction_selection_df['recording_id'].is_unique, )

    register_dataset_check( category, "Distinct reconstruction feature indices",
        reconstruction_selection_df['feature_index'].is_unique, )

    register_dataset_check( category, "All reconstruction observations are benchmark eligible",
        reconstruction_selection_df['benchmark_eligible'].eq(True).all(), )

    register_dataset_check( category, "No independent test observations used in reconstruction",
        reconstruction_selection_df['protocol_b_partition'].eq('development').all(), )

    require_dataset_validation_category(category)

    # 2.11.10.3. Define independent Log-Mel reconstruction

    def reconstruct_log_mel_feature( audio_segment, preprocessing_config, ):
        """
        Reconstruct one unstandardized Log-Mel spectrogram.

        The implementation explicitly derives the STFT,
        power spectrogram, Mel filter bank and logarithmic
        representation from the preprocessing configuration.

        No learned normalization parameters are used.
        """
        cfg = preprocessing_config
        audio_segment = np.asarray(audio_segment, dtype=np.float32)
        if audio_segment.shape != (SEGMENT_SAMPLES,):
            raise ValueError(f'Unexpected segment shape: {audio_segment.shape}')
        if not np.isfinite(audio_segment).all():
            raise ValueError('Non-finite audio samples detected.')

        # Step 1: Compute the complex-valued STFT.
        stft_matrix = librosa.stft( y=audio_segment, n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
            win_length=cfg["win_length"], window=cfg["window"], center=cfg["center"], pad_mode=cfg["pad_mode"], )

        # Step 2: Convert complex STFT coefficients
        # into a magnitude-based power representation.
        power_spectrogram = ( np.abs(stft_matrix) ** cfg['power'] )

        # Step 3: Construct the configured Mel filter bank.
        mel_filter_bank = librosa.filters.mel( sr=cfg["sample_rate"], n_fft=cfg["n_fft"], n_mels=cfg["n_mels"],
            fmin=cfg["fmin"], fmax=cfg["fmax"], htk=cfg["htk"], norm=cfg["mel_norm"], dtype=np.float32, )

        # Step 4: Project the power spectrum onto
        # the Mel frequency scale.
        mel_power_spectrogram = np.einsum('...ft,mf->...mt', power_spectrogram, mel_filter_bank, optimize=True)

        # Step 5: Apply logarithmic power compression.
        log_mel_spectrogram = librosa.power_to_db( mel_power_spectrogram, ref=cfg["db_reference"],
            amin=cfg["amin"], top_db=cfg["top_db"], )

        # Step 6: Add the channel dimension expected by CNNs.
        reconstructed_feature = np.ascontiguousarray(log_mel_spectrogram[..., np.newaxis], dtype=np.float32)
        return reconstructed_feature

    # 2.11.10.4. Reconstruct and compare stored spectrograms

    feature_reconstruction_records = []

    for segment in progress_bar( reconstruction_selection_df.to_dict("records"),
        desc="Reconstructing selected Log-Mel spectrograms", ):
        feature_index = int(segment['feature_index'])
        waveform_index = int(segment['waveform_index'])
        start_sample = int(segment['start_sample'])
        end_sample = int(segment['end_sample'])

        # Recover the corresponding standardized audio segment.
        original_segment = reconstruction_audio[waveform_index, start_sample:end_sample]

        # Recalculate the Log-Mel representation independently.
        reconstructed_feature = reconstruct_log_mel_feature(original_segment, PREPROCESSING_CONFIG)

        # Retrieve the originally stored representation.
        stored_feature = reconstruction_features[feature_index]
        shape_matches = ( reconstructed_feature.shape == stored_feature.shape == tuple(INPUT_SHAPE) )
        if not shape_matches:
            raise ValueError(f'Reconstruction shape mismatch for feature {feature_index}')

        # Use float64 for numerical error calculations.
        # This avoids unnecessary rounding in the audit itself.
        reconstructed_values = reconstructed_feature.astype(np.float64)
        stored_values = stored_feature.astype(np.float64)
        absolute_error = np.abs(reconstructed_values - stored_values)
        elementwise_tolerance = ( reconstruction_atol + reconstruction_rtol * np.abs(stored_values) )
        tolerance_violations = int(np.count_nonzero(absolute_error > elementwise_tolerance))
        all_values_close = bool( np.allclose( reconstructed_values, stored_values, atol=reconstruction_atol,
                rtol=reconstruction_rtol, equal_nan=False, ) )
        feature_reconstruction_records.append({ "feature_index": feature_index,
            "segment_id": segment["segment_id"], "recording_id": segment["recording_id"],
            "genre": segment["genre"], "compared_values": stored_feature.size, "shape_matches": shape_matches,
            "dtype_matches": ( reconstructed_feature.dtype == stored_feature.dtype ),
            "all_values_finite": bool(np.isfinite(reconstructed_feature).all()),
            "exact_numerical_match": bool(np.array_equal(reconstructed_feature, stored_feature)),
            "maximum_absolute_error_db": float(absolute_error.max()),
            "mean_absolute_error_db": float(absolute_error.mean()),
            "root_mean_squared_error_db": float(np.sqrt(np.mean(absolute_error ** 2))),
            "tolerance_violations": tolerance_violations, "all_values_within_tolerance": all_values_close, })

    feature_reconstruction_df = pd.DataFrame(feature_reconstruction_records)

    print("\nFEATURE RECONSTRUCTION RESULTS")

    display( feature_reconstruction_df[ [ "feature_index", "genre", "shape_matches", "exact_numerical_match",
                "maximum_absolute_error_db", "mean_absolute_error_db", "tolerance_violations",
                "all_values_within_tolerance", ] ] )

    # 2.11.10.5. Summarize numerical reconstruction errors

    feature_reconstruction_seconds = ( perf_counter() - feature_reconstruction_start )

    feature_reconstruction_summary = { "reconstructed_spectrograms": ( len(feature_reconstruction_df) ),
        "compared_numerical_values": int(feature_reconstruction_df['compared_values'].sum()),
        "exact_numerical_matches": int(feature_reconstruction_df['exact_numerical_match'].sum()),
        "spectrograms_within_tolerance": int(feature_reconstruction_df['all_values_within_tolerance'].sum()),
        "maximum_absolute_error_db": float(feature_reconstruction_df['maximum_absolute_error_db'].max()),
        "mean_absolute_error_db": float(feature_reconstruction_df['mean_absolute_error_db'].mean()),
        "global_root_mean_squared_error_db": float( np.sqrt( np.average(
                    feature_reconstruction_df['root_mean_squared_error_db'].to_numpy() ** 2,
                    weights=feature_reconstruction_df['compared_values'].to_numpy(), ) ) ),
        "total_tolerance_violations": int(feature_reconstruction_df['tolerance_violations'].sum()),
        "absolute_tolerance": reconstruction_atol, "relative_tolerance": reconstruction_rtol,
        "reconstruction_seconds": ( feature_reconstruction_seconds ), }

    feature_reconstruction_summary_df = pd.DataFrame( feature_reconstruction_summary.items(),
        columns=["Metric", "Value"], )

    print("\nFEATURE RECONSTRUCTION SUMMARY")

    display(feature_reconstruction_summary_df)

    feature_reconstruction_failures_df = (
        feature_reconstruction_df.loc[~feature_reconstruction_df['all_values_within_tolerance']].copy() )

    if feature_reconstruction_failures_df.empty:
        print('\nNo feature reconstruction tolerance violations detected.')

    else:
        print("\nFEATURE RECONSTRUCTION ANOMALIES")
        display(feature_reconstruction_failures_df)

    # 2.11.10.6. Register feature reconstruction checks

    register_dataset_check( category, "All selected spectrograms reconstructed",
        len(feature_reconstruction_df) == expected_reconstruction_count, )

    register_dataset_check( category, "Expected number of reconstructed numerical values",
        feature_reconstruction_summary['compared_numerical_values'] == (
            expected_reconstruction_count * int(np.prod(INPUT_SHAPE)) ), )

    register_dataset_check( category, "All reconstructed spectrogram shapes match",
        feature_reconstruction_df['shape_matches'].all(), )

    register_dataset_check( category, "All reconstructed numerical representations match",
        feature_reconstruction_df['dtype_matches'].all(), )

    register_dataset_check( category, "All reconstructed numerical values are finite",
        feature_reconstruction_df['all_values_finite'].all(), )

    register_dataset_check( category, "All reconstructed features match stored features within tolerance",
        feature_reconstruction_df['all_values_within_tolerance'].all(), )

    register_dataset_check( category, "No elementwise reconstruction tolerance violations",
        feature_reconstruction_summary['total_tolerance_violations'] == 0, )

    register_dataset_check( category, "All reconstructed features are numerically identical",
        feature_reconstruction_df['exact_numerical_match'].all(), (
            f"{feature_reconstruction_summary['exact_numerical_matches']}/" f"{expected_reconstruction_count}" ),
        mandatory=False, )

    feature_reconstruction_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print('\nFeature extraction reproducibility validated successfully.')

    # 2.11.11. FILE INTEGRITY AND FINGERPRINTING

    print("\n" + "=" * 75)
    print("FILE INTEGRITY AND FINGERPRINTING")

    category = "File integrity"

    file_integrity_start = perf_counter()

    # 2.11.11.1. Define streaming SHA-256 calculation

    from src.integrity import file_sha256 as calculate_validation_sha256

    # 2.11.11.2. Identify mandatory stored preprocessing artifacts

    # Register only the nine artifacts produced before serialization.
    # Files remaining from an earlier Section 2.12 execution are not
    # immutable preprocessing artifacts and must not enter this registry.
    validation_artifact_paths = {
        "standardized_audio": Path(PREPROCESSED_AUDIO_PATH),
        "audio_preprocessing_metadata": Path(AUDIO_PREPROCESSING_METADATA_PATH),
        "log_mel_features": Path(FEATURES_PATH),
        "class_mapping.json": PROCESSED_DIR / "class_mapping.json",
        "feature_extraction_metadata.csv": PROCESSED_DIR / "feature_extraction_metadata.csv",
        "feature_extraction_summary.json": PROCESSED_DIR / "feature_extraction_summary.json",
        "label_encoding_summary.json": PROCESSED_DIR / "label_encoding_summary.json",
        "normalization_strategy_summary.json": PROCESSED_DIR / "normalization_strategy_summary.json",
        "segment_metadata.csv": PROCESSED_DIR / "segment_metadata.csv",
    }

    for artifact_name, artifact_path in ( validation_artifact_paths.items() ):
        register_dataset_check( category, f"Artifact exists: {artifact_name}", artifact_path.is_file(),
            artifact_path.name, )

    require_dataset_validation_category(category)

    # 2.11.11.3. Inspect artifact size and calculate fingerprints

    file_fingerprint_records = []

    for artifact_name, artifact_path in progress_bar( list(validation_artifact_paths.items()),
        desc="Calculating SHA-256 artifact fingerprints", ):
        artifact_start = perf_counter()
        initial_file_stat = artifact_path.stat()
        artifact_sha256 = calculate_validation_sha256(artifact_path)
        final_file_stat = artifact_path.stat()
        unchanged_during_hashing = ( initial_file_stat.st_size == final_file_stat.st_size
            and initial_file_stat.st_mtime_ns == final_file_stat.st_mtime_ns )
        file_fingerprint_records.append({ "artifact": artifact_name, "relative_path": (
                artifact_path.relative_to(PROJECT_DIR).as_posix() ), "size_bytes": final_file_stat.st_size,
            "size_mib": ( final_file_stat.st_size / 1024 ** 2 ), "sha256": artifact_sha256,
            "unchanged_during_hashing": ( unchanged_during_hashing ), "hashing_seconds": (
                perf_counter() - artifact_start ), })

    file_fingerprint_df = pd.DataFrame(file_fingerprint_records)

    print("\nPREPROCESSING ARTIFACT FINGERPRINTS")

    display(file_fingerprint_df)

    # 2.11.11.4. Validate NumPy artifact storage consistency

    # NumPy .npy files contain a header followed by
    # the stored numerical array.
    #
    # The memory-mapped offset identifies the beginning
    # of the numerical payload.

    expected_audio_payload_bytes = ( reconstruction_audio.size * reconstruction_audio.dtype.itemsize )

    expected_feature_payload_bytes = ( reconstruction_features.size * reconstruction_features.dtype.itemsize )

    expected_audio_file_bytes = ( reconstruction_audio.offset + expected_audio_payload_bytes )

    expected_feature_file_bytes = ( reconstruction_features.offset + expected_feature_payload_bytes )

    numpy_storage_validation_df = pd.DataFrame([ { "artifact": "standardized_audio",
            "payload_bytes": expected_audio_payload_bytes, "header_bytes": reconstruction_audio.offset,
            "expected_file_bytes": expected_audio_file_bytes, "observed_file_bytes": (
                PREPROCESSED_AUDIO_PATH.stat().st_size ), }, { "artifact": "log_mel_features",
            "payload_bytes": expected_feature_payload_bytes, "header_bytes": reconstruction_features.offset,
            "expected_file_bytes": expected_feature_file_bytes, "observed_file_bytes": (
                FEATURES_PATH.stat().st_size ), }, ])

    numpy_storage_validation_df["file_size_matches"] = (
        numpy_storage_validation_df['expected_file_bytes'] == numpy_storage_validation_df['observed_file_bytes'] )

    print("\nNUMPY ARTIFACT STORAGE VALIDATION")

    display(numpy_storage_validation_df)

    # 2.11.11.5. Validate serialized audio metadata

    stored_audio_metadata_df = pd.read_csv(AUDIO_PREPROCESSING_METADATA_PATH)

    stored_audio_metadata_columns = [ "recording_id", "waveform_index", "genre", "acoustic_group_id",
        "processed_n_samples", "padded_samples", ]

    stored_audio_metadata_complete = (
        set(stored_audio_metadata_columns).issubset(stored_audio_metadata_df.columns) )

    register_dataset_check( category, "Stored audio metadata contains essential columns",
        stored_audio_metadata_complete, )

    register_dataset_check( category, "Stored audio metadata contains expected recordings",
        len(stored_audio_metadata_df) == len(audio_preprocessing_df), )

    require_dataset_validation_category(category)

    stored_audio_metadata_ordered_df = (
        stored_audio_metadata_df.sort_values('waveform_index').reset_index(drop=True) )

    reference_audio_metadata_ordered_df = (
        audio_preprocessing_df.sort_values('waveform_index').reset_index(drop=True) )

    stored_metadata_comparison_records = []

    for column in stored_audio_metadata_columns:
        matching_values = (
            stored_audio_metadata_ordered_df[column].eq(reference_audio_metadata_ordered_df[column]).fillna(False)
        )
        mismatch_count = int((~matching_values).sum())
        stored_metadata_comparison_records.append({ "metadata_column": column, "mismatches": mismatch_count,
            "all_values_match": mismatch_count == 0, })

    stored_audio_metadata_comparison_df = pd.DataFrame(stored_metadata_comparison_records)

    print("\nSERIALIZED AUDIO METADATA COMPARISON")

    display(stored_audio_metadata_comparison_df)

    register_dataset_check( category, "Serialized audio metadata matches in-memory reference",
        stored_audio_metadata_comparison_df['all_values_match'].all(), )

    # 2.11.11.6. Consolidate artifact integrity checks

    register_dataset_check( category, "All inspected artifacts are nonempty",
        file_fingerprint_df['size_bytes'].gt(0).all(), )

    register_dataset_check( category, "All artifacts have valid SHA-256 fingerprint representations",
        file_fingerprint_df['sha256'].str.fullmatch('[0-9a-f]{64}').all(), )

    register_dataset_check( category, "No detected file size or modification-time changes during hashing",
        file_fingerprint_df['unchanged_during_hashing'].all(), )

    register_dataset_check( category, "All mandatory NumPy artifact sizes match expected storage",
        numpy_storage_validation_df['file_size_matches'].all(), )

    register_dataset_check( category, "Stored feature collection remains read-only",
        not reconstruction_features.flags.writeable, )

    register_dataset_check( category, "Stored audio collection remains read-only",
        not reconstruction_audio.flags.writeable, )

    file_integrity_seconds = ( perf_counter() - file_integrity_start )

    file_integrity_summary = { "inspected_artifacts": len(file_fingerprint_df),
        "generated_sha256_fingerprints": len(file_fingerprint_df),
        "total_inspected_bytes": int(file_fingerprint_df['size_bytes'].sum()),
        "total_inspected_mib": float(file_fingerprint_df['size_mib'].sum()), "standardized_audio_payload_bytes": (
            expected_audio_payload_bytes ), "log_mel_feature_payload_bytes": ( expected_feature_payload_bytes ),
        "all_numpy_file_sizes_match": bool(numpy_storage_validation_df['file_size_matches'].all()),
        "reference_sha256_comparison_performed": False, "file_integrity_seconds": ( file_integrity_seconds ), }

    file_integrity_summary_df = pd.DataFrame(file_integrity_summary.items(), columns=['Metric', 'Value'])

    print("\nFILE INTEGRITY SUMMARY")

    display(file_integrity_summary_df)

    file_integrity_validation_df = ( display_dataset_validation_category(category) )

    require_dataset_validation_category(category)

    print('\nFile structure and storage consistency validated successfully.')

    print('SHA-256 fingerprints generated for subsequent artifact integrity verification.')

    # 2.11.12. CONSOLIDATED DATASET VALIDATION

    print("\n" + "=" * 75)
    print("CONSOLIDATED DATASET VALIDATION")

    # 2.11.12.1. Consolidate all validation results

    final_dataset_validation_df = pd.DataFrame(integrated_validation_results)

    final_dataset_validation_summary_df = (
        final_dataset_validation_df.groupby(['Category', 'Mandatory'], sort=False).agg(
            passed_checks=("Passed", "sum"), total_checks=("Passed", "size"), ) .reset_index() )

    final_dataset_validation_summary_df['failed_checks'] = (
        final_dataset_validation_summary_df['total_checks'] - final_dataset_validation_summary_df['passed_checks']
    )

    final_dataset_validation_summary_df['all_checks_passed'] = (
        final_dataset_validation_summary_df['failed_checks'].eq(0) )

    print("\nFINAL VALIDATION SUMMARY BY CATEGORY")

    display(final_dataset_validation_summary_df)

    final_mandatory_checks_df = ( final_dataset_validation_df.loc[final_dataset_validation_df['Mandatory']].copy()
    )

    final_diagnostic_checks_df = (
        final_dataset_validation_df.loc[~final_dataset_validation_df['Mandatory']].copy() )

    failed_mandatory_checks_df = ( final_mandatory_checks_df.loc[~final_mandatory_checks_df['Passed']].copy() )

    failed_diagnostic_checks_df = ( final_diagnostic_checks_df.loc[~final_diagnostic_checks_df['Passed']].copy() )

    expected_validation_categories = { "Structural integrity", "Numerical integrity",
        "Feature-to-target alignment", "Recording and segment integrity", "Acoustic group integrity",
        "Experimental partition integrity", "Configuration consistency", "Feature extraction reproducibility",
        "File integrity", }

    observed_validation_categories = set(final_dataset_validation_df['Category'])

    missing_validation_categories = ( expected_validation_categories - observed_validation_categories )

    all_mandatory_checks_passed = ( failed_mandatory_checks_df.empty and not missing_validation_categories
        and len(final_mandatory_checks_df) > 0 )

    all_diagnostic_checks_passed = ( failed_diagnostic_checks_df.empty )

    # 2.11.12.2. Construct the final validation summary

    final_validation_cell_seconds = ( perf_counter() - final_validation_start )

    final_dataset_validation_summary = { "validated_recordings": (
            validation_metadata_df['recording_id'].nunique() ), "validated_acoustic_groups": (
            validation_metadata_df['acoustic_group_id'].nunique() ),
        "validated_segments": len(validation_metadata_df), "validated_musical_genres": (
            validation_metadata_df['genre'].nunique() ), "feature_shape": list(reconstruction_features.shape),
        "feature_dtype": str(reconstruction_features.dtype),
        "validation_categories": len(observed_validation_categories),
        "missing_validation_categories": sorted(missing_validation_categories),
        "mandatory_checks_passed": int(final_mandatory_checks_df['Passed'].sum()),
        "mandatory_checks_total": len(final_mandatory_checks_df),
        "mandatory_checks_failed": len(failed_mandatory_checks_df),
        "diagnostic_checks_passed": int(final_diagnostic_checks_df['Passed'].sum()),
        "diagnostic_checks_total": len(final_diagnostic_checks_df),
        "diagnostic_checks_failed": len(failed_diagnostic_checks_df),
        "individual_partition_checks_passed": int(integrated_partition_checks_df['passed'].sum()),
        "individual_partition_checks_total": len(integrated_partition_checks_df), "reconstructed_spectrograms": (
            feature_reconstruction_summary['reconstructed_spectrograms'] ),
        "reconstruction_tolerance_violations": ( feature_reconstruction_summary['total_tolerance_violations'] ),
        "generated_artifact_fingerprints": len(file_fingerprint_df),
        "all_mandatory_checks_passed": bool(all_mandatory_checks_passed),
        "all_diagnostic_checks_passed": bool(all_diagnostic_checks_passed),
        "normalization_parameters_fitted_in_current_cell": False,
        "predictive_models_trained_in_current_cell": False, "selected_experimental_protocol": (
            EVALUATION_CONFIG["selected_protocol"] ), "final_validation_cell_seconds": (
            final_validation_cell_seconds ), }

    final_dataset_validation_overview_df = pd.DataFrame( final_dataset_validation_summary.items(),
        columns=["Metric", "Value"], )

    print("\nFINAL DATASET VALIDATION OVERVIEW")

    display(final_dataset_validation_overview_df)

    # 2.11.12.3. Report mandatory and diagnostic failures

    if not failed_mandatory_checks_df.empty:
        print("\nFAILED MANDATORY VALIDATION CHECKS")
        display(failed_mandatory_checks_df)

    if missing_validation_categories:
        print("\nMISSING VALIDATION CATEGORIES")
        print(sorted(missing_validation_categories))

    if not failed_diagnostic_checks_df.empty:
        print("\nDIAGNOSTIC CHECKS REQUIRING INTERPRETATION")
        display(failed_diagnostic_checks_df)
        print('Diagnostic differences do not automatically invalidate the dataset.')

    # 2.11.12.4. Final dataset readiness decision

    print("\n" + "=" * 75)
    print("FINAL DATASET READINESS")

    print(f"Mandatory checks passed: {final_mandatory_checks_df['Passed'].sum()}/{len(final_mandatory_checks_df)}")

    print( "Diagnostic checks passed: " f"{final_diagnostic_checks_df['Passed'].sum()}/"
        f"{len(final_diagnostic_checks_df)}" )

    print( "Individual experimental partition checks passed: "
        f"{integrated_partition_checks_df['passed'].sum()}/" f"{len(integrated_partition_checks_df)}" )

    print(f'Final validation cell execution time: {final_validation_cell_seconds:.4f} seconds')

    print("\nNo original audio files were modified.")
    print("No original feature values were modified.")
    print("No original target values were modified.")
    print("No experimental partition assignments were modified.")
    print("No normalization parameters were fitted in this cell.")
    print("No predictive models were trained in this cell.")

    if not all_mandatory_checks_passed:
        raise RuntimeError( "Integrated dataset validation failed. "
            "Investigate the reported mandatory failures " "before proceeding to dataset serialization." )

    print("\nINTEGRATED DATASET VALIDATION PASSED.")

    print( "The dataset satisfies the mandatory structural, " "numerical, metadata, experimental partition, "
        "configuration, reconstruction and file " "storage validation requirements." )

    # ---- Source notebook code cell 51 ----
    print("\n[Preprocessing stage 51]", flush=True)
    # 2.12. DATASET SERIALIZATION

    # 2.12.11. Serialization Configuration

    from datetime import datetime, timezone

    serialization_start_time = perf_counter()

    print("DATASET SERIALIZATION")

    # Define the serialization strategy.
    #
    # The existing numerical feature artifact will be reused.
    # No normalized feature collection or separate experimental
    # partition arrays will be generated.

    SERIALIZATION_CONFIG = { "dataset_version": "1.0.0", "manifest_schema_version": "1.0",
        "feature_format": "npy", "target_format": "npy", "metadata_format": "csv", "configuration_format": "json",
        "metadata_encoding": "utf-8", "feature_dtype": "float32", "target_dtype": "int32",
        "fingerprint_algorithm": "sha256", "fingerprint_chunk_size": 8 * 1024 * 1024,
        "reuse_existing_features": True, "preserve_intermediate_artifacts": True,
        "store_normalized_features": False, "store_separate_partition_arrays": False,
        "fit_normalization_parameters": False, "modify_experimental_partitions": False,
        "selected_experimental_protocol": ( EVALUATION_CONFIG["selected_protocol"] ), }

    # Define the final artifact paths.
    #
    # Existing intermediate artifacts are preserved.
    # The final encoded segment metadata is stored separately
    # from the original segmentation metadata.

    SERIALIZED_FEATURES_PATH = FEATURES_PATH

    SERIALIZED_TARGETS_PATH = ( PROCESSED_DIR / "labels.npy" )

    TRAINING_METADATA_PATH = ( PROCESSED_DIR / "training_metadata.csv" )

    SERIALIZED_RECORDING_METADATA_PATH = ( PROCESSED_DIR / "recording_metadata.csv" )

    SERIALIZED_PREPROCESSING_CONFIG_PATH = ( PROCESSED_DIR / "preprocessing_config.json" )

    SERIALIZED_EVALUATION_CONFIG_PATH = ( PROCESSED_DIR / "evaluation_config.json" )

    SERIALIZED_VALIDATION_SUMMARY_PATH = ( PROCESSED_DIR / "dataset_validation_summary.json" )

    DATASET_MANIFEST_PATH = ( PROCESSED_DIR / "dataset_manifest.json" )

    print("\nSERIALIZATION CONFIGURATION")

    display(pd.DataFrame(SERIALIZATION_CONFIG.items(), columns=['Parameter', 'Value']))

    # 2.12.12. Serialization Utility Functions

    from src.integrity import file_sha256 as calculate_artifact_sha256

    def json_serialization_default(value):
        """
        Convert supported NumPy and Python objects into
        JSON-compatible representations.

        Unsupported objects raise an explicit exception.
        """
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, (datetime, pd.Timestamp)):
            return value.isoformat()
        raise TypeError(f'Unsupported JSON serialization type: {type(value)}')

    def write_json_atomically(data, destination):
        """
        Serialize a JSON artifact through a temporary file.

        The destination is replaced only after the temporary
        JSON file has been successfully written and reloaded.
        """
        destination = Path(destination)
        temporary_path = destination.with_name(destination.name + '.tmp')
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with temporary_path.open('w', encoding='utf-8') as file:
                json.dump( data, file, indent=4, ensure_ascii=False, allow_nan=False,
                    default=json_serialization_default, )

            # Confirm that the temporary artifact is readable.
            with temporary_path.open('r', encoding='utf-8') as file:
                json.load(file)
            os.replace(temporary_path, destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return destination

    def write_csv_atomically(dataframe, destination):
        """
        Serialize a DataFrame without including its Pandas index.

        A temporary file is used to reduce the risk of leaving
        a partially written destination artifact.
        """
        destination = Path(destination)
        temporary_path = destination.with_name(destination.name + '.tmp')
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            dataframe.to_csv(temporary_path, index=False, encoding=SERIALIZATION_CONFIG['metadata_encoding'])
            if temporary_path.stat().st_size == 0:
                raise RuntimeError('The temporary CSV artifact is empty.')
            os.replace(temporary_path, destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return destination

    def write_numpy_atomically(array, destination):
        """
        Serialize a numerical array without Python object pickling.

        The temporary array is reloaded and compared against
        the original before replacing the destination.
        """
        destination = Path(destination)
        temporary_path = destination.with_name(destination.name + '.tmp')
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:

            # Using an open file prevents NumPy from automatically
            # appending an additional .npy filename extension.
            with temporary_path.open("wb") as file:
                np.save(file, array, allow_pickle=False)
            reloaded_array = np.load(temporary_path, allow_pickle=False)
            if reloaded_array.shape != array.shape:
                raise RuntimeError('Temporary NumPy array shape mismatch.')
            if reloaded_array.dtype != array.dtype:
                raise RuntimeError('Temporary NumPy array dtype mismatch.')
            if not np.array_equal(reloaded_array, array):
                raise RuntimeError('Temporary NumPy array value mismatch.')
            del reloaded_array
            os.replace(temporary_path, destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return destination

    # 2.12.13. Serialization Input Preparation

    print("\n" + "=" * 75)
    print("SERIALIZATION INPUT PREPARATION")

    # Load the existing feature artifact using read-only
    # memory mapping.

    serialization_features = np.load(SERIALIZED_FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    # Prepare a separate copy of the encoded metadata.
    #
    # Sorting by feature index guarantees that metadata rows
    # correspond to the numerical feature and target arrays.

    serialization_segment_metadata_df = (
        encoded_feature_metadata_df.copy(deep=True).sort_values('feature_index').reset_index(drop=True) )

    # Prepare the numerical classification targets without
    # modifying the original encoded target collection.

    serialization_targets = np.array(encoded_labels, dtype=np.int32, copy=True)

    serialization_targets.setflags(write=False)

    # Preserve the authoritative recording-level metadata.

    serialization_recording_metadata_df = (
        partition_manifest_df.copy(deep=True).sort_values('recording_id').reset_index(drop=True) )

    # Associate each retained recording with its deterministic
    # numerical musical genre identifier.

    recording_class_ids = ( serialization_recording_metadata_df['genre'].map(genre_to_class) )

    if recording_class_ids.isna().any():
        raise ValueError('Unknown musical genre in recording metadata.')

    # If a class identifier already exists, confirm that it
    # agrees with the deterministic class mapping.

    if "class_id" in serialization_recording_metadata_df.columns:
        existing_recording_classes = ( serialization_recording_metadata_df['class_id'].to_numpy() )
        if not np.array_equal(existing_recording_classes, recording_class_ids.to_numpy()):
            raise ValueError('Existing recording class identifiers do not match the class mapping.')

    serialization_recording_metadata_df["class_id"] = ( recording_class_ids.astype(np.int32) )

    # Define the expected dataset dimensions.

    expected_serialized_feature_shape = ( N_EXPECTED_SEGMENTS, *INPUT_SHAPE, )

    expected_serialized_target_shape = ( N_EXPECTED_SEGMENTS, )

    print("\nSERIALIZATION INPUT SUMMARY")

    serialization_input_summary_df = pd.DataFrame( [ ( "Feature shape", serialization_features.shape, ), (
                "Feature dtype", str(serialization_features.dtype), ), ( "Target shape",
                serialization_targets.shape, ), ( "Target dtype", str(serialization_targets.dtype), ), (
                "Segment metadata shape", serialization_segment_metadata_df.shape, ), (
                "Recording metadata shape", serialization_recording_metadata_df.shape, ), ( "Retained recordings",
                serialization_segment_metadata_df['recording_id'].nunique(), ), ( "Retained acoustic groups",
                serialization_segment_metadata_df['acoustic_group_id'].nunique(), ), ( "Musical genres",
                serialization_segment_metadata_df['genre'].nunique(), ), ], columns=["Metric", "Value"], )

    display(serialization_input_summary_df)

    # 2.12.14. Pre-Serialization Integrity Validation

    print("\n" + "=" * 75)
    print("PRE-SERIALIZATION INTEGRITY VALIDATION")

    serialization_required_columns = [ "feature_index", "segment_index", "segment_id", "recording_id",
        "acoustic_group_id", "genre", "class_id", "waveform_index", "start_sample", "end_sample",
        "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold", "benchmark_eligible",
        *all_partition_columns, ]

    missing_serialization_columns = sorted(
        set(serialization_required_columns) - set(serialization_segment_metadata_df.columns) )

    if missing_serialization_columns:
        raise ValueError(f'Missing essential serialization metadata columns: {missing_serialization_columns}')

    # Retrieve the complete historical feature fingerprint
    # from the previously validated feature artifact.

    reference_feature_sha256 = original_feature_checksum

    validated_feature_sha256 = (
        file_fingerprint_df.loc[file_fingerprint_df['artifact'].eq('log_mel_features'), 'sha256'].iloc[0] )

    # Recalculate the fingerprint directly from the existing
    # feature file before serializing additional artifacts.

    serialization_feature_sha256 = ( calculate_artifact_sha256(SERIALIZED_FEATURES_PATH) )

    # Reconstruct targets independently from descriptive labels.

    serialization_reconstructed_targets = ( serialization_segment_metadata_df['genre'].map(genre_to_class) )

    if serialization_reconstructed_targets.isna().any():
        raise ValueError('Unknown musical genre in segment metadata.')

    serialization_reconstructed_targets = ( serialization_reconstructed_targets.to_numpy(dtype=np.int32) )

    # Compare all experimental partition assignments against
    # the authoritative recording-level manifest.

    serialization_partition_reference = ( partition_manifest_df.set_index('recording_id') )

    serialization_partition_comparison_records = []

    for column in all_partition_columns:
        expected_values = (
            serialization_segment_metadata_df['recording_id'].map(serialization_partition_reference[column]) )
        observed_values = ( serialization_segment_metadata_df[column] )
        matching_values = ( observed_values.eq(expected_values).fillna(False) )
        mismatch_count = int((~matching_values).sum())
        serialization_partition_comparison_records.append( { "partition_column": column,
                "compared_segments": len(observed_values), "mismatches": mismatch_count,
                "all_values_match": mismatch_count == 0, } )

    serialization_partition_comparison_df = pd.DataFrame(serialization_partition_comparison_records)

    # Confirm the integrated validation status before writing
    # the final training artifacts.

    pre_serialization_checks = { "Integrated dataset validation passed": (
            final_dataset_validation_summary['all_mandatory_checks_passed'] ),
        "Existing feature artifact is available": ( SERIALIZED_FEATURES_PATH.is_file() ),
        "Expected feature dimensions": ( serialization_features.shape == expected_serialized_feature_shape ),
        "Expected feature dtype": ( serialization_features.dtype == np.dtype('float32') ),
        "Feature collection is memory-mapped": ( isinstance(serialization_features, np.memmap) ),
        "Feature collection is read-only": ( not serialization_features.flags.writeable ),
        "Expected target dimensions": ( serialization_targets.shape == expected_serialized_target_shape ),
        "Expected target dtype": ( serialization_targets.dtype == np.dtype('int32') ),
        "Original encoded target dtype is preserved": ( np.asarray(encoded_labels).dtype == np.dtype('int32') ),
        "Serialized targets match original targets": ( np.array_equal(serialization_targets, encoded_labels) ),
        "Target collection is read-only": ( not serialization_targets.flags.writeable ),
        "Feature and target observation counts match": ( len(serialization_features) == len(serialization_targets)
        ), "Segment metadata observation count matches": (
            len(serialization_segment_metadata_df) == N_EXPECTED_SEGMENTS ),
        "Expected recording metadata observation count": (
            len(serialization_recording_metadata_df) == N_CURATED_RECORDINGS ),
        "Expected number of acoustic groups": (
            serialization_segment_metadata_df['acoustic_group_id'].nunique() == N_ACOUSTIC_GROUPS ),
        "Expected number of musical genres": ( serialization_segment_metadata_df['genre'].nunique() == NUM_CLASSES
        ), "All essential metadata columns are available": ( not missing_serialization_columns ),
        "Metadata column names are unique": ( serialization_segment_metadata_df.columns.is_unique ),
        "No missing essential metadata values": (
            not serialization_segment_metadata_df[serialization_required_columns].isna().any().any() ),
        "Feature indices are continuous and ordered": ( np.array_equal(
                serialization_segment_metadata_df['feature_index'].to_numpy(), np.arange(N_EXPECTED_SEGMENTS), )
        ), "Feature and segment indices match": ( np.array_equal(
                serialization_segment_metadata_df['feature_index'].to_numpy(),
                serialization_segment_metadata_df['segment_index'].to_numpy(), ) ),
        "Segment identifiers are unique": ( serialization_segment_metadata_df['segment_id'].is_unique ),
        "Recording identifiers are unique": ( serialization_recording_metadata_df['recording_id'].is_unique ),
        "Recording membership is preserved": ( set(serialization_segment_metadata_df['recording_id'])
            == set(serialization_recording_metadata_df['recording_id']) ),
        "All numerical target identifiers are valid": (
            np.all((serialization_targets >= 0) & (serialization_targets < NUM_CLASSES)) ),
        "All expected numerical classes are represented": (
            np.array_equal(np.unique(serialization_targets), np.arange(NUM_CLASSES)) ),
        "Metadata targets match numerical targets": (
            np.array_equal(serialization_segment_metadata_df['class_id'].to_numpy(), serialization_targets) ),
        "Reconstructed targets match numerical targets": (
            np.array_equal(serialization_reconstructed_targets, serialization_targets) ),
        "All experimental partition assignments are preserved": (
            serialization_partition_comparison_df['all_values_match'].all() ),
        "Historical feature fingerprint is unchanged": ( serialization_feature_sha256 == reference_feature_sha256
        ), "Validated feature fingerprint is unchanged": (
            serialization_feature_sha256 == validated_feature_sha256 ),
        "Existing class mapping artifact is available": ( CLASS_MAPPING_PATH.is_file() ),
        "Experimental protocol remains unselected": ( EVALUATION_CONFIG['selected_protocol'] is None ),
        "Normalization epsilon is correctly configured": ( PREPROCESSING_CONFIG['normalization_epsilon'] == 1e-08
        ), "Training-dependent normalization remains deferred": (
            PREPROCESSING_CONFIG['normalization_fit_scope'] == 'training_only'
            and not SERIALIZATION_CONFIG['fit_normalization_parameters'] ),
        "Stored features precede Z-score normalization": ( PREPROCESSING_CONFIG['store_before_zscore'] ),
        "No separate normalized dataset will be generated": (
            not SERIALIZATION_CONFIG['store_normalized_features'] ),
        "No separate experimental arrays will be generated": (
            not SERIALIZATION_CONFIG['store_separate_partition_arrays'] ), }

    pre_serialization_validation_df = pd.DataFrame(
        [{'Validation check': name, 'Passed': bool(result)} for name, result in pre_serialization_checks.items()]
    )

    display(pre_serialization_validation_df)

    failed_pre_serialization_checks = (
        pre_serialization_validation_df.loc[~pre_serialization_validation_df['Passed']] )

    if not failed_pre_serialization_checks.empty:
        display(failed_pre_serialization_checks)
        raise RuntimeError( "Pre-serialization integrity validation failed. "
            "No final training artifacts have been written." )

    print( "\nPassed pre-serialization checks: " f"{pre_serialization_validation_df['Passed'].sum()}/"
        f"{len(pre_serialization_validation_df)}" )

    print("\nEXPERIMENTAL PARTITION PRESERVATION")

    display(serialization_partition_comparison_df)

    print("\nFEATURE ARTIFACT INTEGRITY")

    print('Historical SHA-256:', reference_feature_sha256)

    print('Current SHA-256:   ', serialization_feature_sha256)

    print('Feature fingerprint unchanged:', serialization_feature_sha256 == reference_feature_sha256)

    # 2.12.15. Configuration Artifact Preparation

    print("\n" + "=" * 75)
    print("CONFIGURATION ARTIFACT PREPARATION")

    # Preserve the original preprocessing configuration
    # together with its derived parameters and software versions.

    serialized_preprocessing_config = { "schema_version": "1.0", "dataset_version": (
            SERIALIZATION_CONFIG["dataset_version"] ), "preprocessing_config": ( PREPROCESSING_CONFIG.copy() ),
        "derived_config": ( DERIVED_CONFIG.copy() ), "normalization_config": ( NORMALIZATION_CONFIG.copy() ),
        "curation_config": ( CURATION_CONFIG.copy() ), "software_versions": ( software_versions ), }

    # Preserve all candidate experimental protocols.
    #
    # The final protocol remains unselected until computational
    # benchmarking has been completed.

    serialized_evaluation_config = { "schema_version": "1.0", "dataset_version": (
            SERIALIZATION_CONFIG["dataset_version"] ), "evaluation_config": ( EVALUATION_CONFIG.copy() ),
        "random_seed": RANDOM_SEED, "partition_columns": ( list(all_partition_columns) ),
        "recording_group_column": ( "recording_id" ), "acoustic_group_column": ( "acoustic_group_id" ),
        "feature_index_column": ( "feature_index" ), "target_column": ( "class_id" ), "benchmark_column": (
            "benchmark_eligible" ), "protocol_selection_pending": True, "normalization_fit_scope": (
            "training_only" ), "independent_test_reserved": True, }

    # Preserve the integrated validation results and the
    # explicitly confirmed historical feature fingerprint.

    serialized_dataset_validation_summary = { "schema_version": "1.0", "dataset_version": (
            SERIALIZATION_CONFIG["dataset_version"] ), "integrated_validation_summary": (
            final_dataset_validation_summary.copy() ), "historical_feature_fingerprint_verification": {
            "algorithm": "sha256", "reference_sha256": ( reference_feature_sha256 ), "current_sha256": (
                serialization_feature_sha256 ), "fingerprints_match": True, },
        "normalization_epsilon_verified": True, "normalization_epsilon": (
            PREPROCESSING_CONFIG['normalization_epsilon'] ), "serialization_round_trip_completed": False, }

    # Confirm that all configuration payloads can be
    # represented as valid JSON before writing any artifacts.

    configuration_payloads = { "preprocessing_config": ( serialized_preprocessing_config ), "evaluation_config": (
            serialized_evaluation_config ), "dataset_validation_summary": ( serialized_dataset_validation_summary
        ), }

    for configuration_name, payload in ( configuration_payloads.items() ):
        json.dumps(payload, allow_nan=False, default=json_serialization_default)
        print(f'{configuration_name}: JSON compatible')

    # 2.12.16. Dataset Artifact Serialization

    print("\n" + "=" * 75)
    print("DATASET ARTIFACT SERIALIZATION")

    artifact_serialization_start = perf_counter()

    serialization_artifact_records = []

    # Define the new artifacts and their corresponding
    # serialization functions.

    serialization_write_operations = [ ( "classification_targets", SERIALIZED_TARGETS_PATH, serialization_targets,
            write_numpy_atomically, ), ( "training_metadata", TRAINING_METADATA_PATH,
            serialization_segment_metadata_df, write_csv_atomically, ), ( "recording_metadata",
            SERIALIZED_RECORDING_METADATA_PATH, serialization_recording_metadata_df, write_csv_atomically, ), (
            "preprocessing_configuration", SERIALIZED_PREPROCESSING_CONFIG_PATH, serialized_preprocessing_config,
            write_json_atomically, ), ( "evaluation_configuration", SERIALIZED_EVALUATION_CONFIG_PATH,
            serialized_evaluation_config, write_json_atomically, ), ( "dataset_validation_summary",
            SERIALIZED_VALIDATION_SUMMARY_PATH, serialized_dataset_validation_summary, write_json_atomically, ), ]

    # Serialize each artifact individually.
    #
    # Record its destination, storage requirements, and
    # serialization execution time.

    for ( artifact_name, artifact_path, artifact_data, serialization_function,
    ) in serialization_write_operations:
        artifact_start_time = perf_counter()
        artifact_previously_existed = ( artifact_path.exists() )
        serialization_function(artifact_data, artifact_path)
        artifact_size_bytes = ( artifact_path.stat().st_size )
        serialization_artifact_records.append( { "artifact": artifact_name, "relative_path": (
                    artifact_path.relative_to(PROJECT_DIR).as_posix() ), "status": (
                    'updated' if artifact_previously_existed else 'created' ), "size_bytes": ( artifact_size_bytes
                ), "size_mib": ( artifact_size_bytes / (1024 ** 2) ), "serialization_seconds": (
                    perf_counter() - artifact_start_time ), } )
        print(f'Serialized: {artifact_path.name}')

    # Register the existing feature and class mapping artifacts
    # without rewriting their contents.

    reused_serialization_artifacts = [ ( "log_mel_features", SERIALIZED_FEATURES_PATH, ), ( "class_mapping",
            CLASS_MAPPING_PATH, ), ]

    for artifact_name, artifact_path in ( reused_serialization_artifacts ):
        artifact_size_bytes = ( artifact_path.stat().st_size )
        serialization_artifact_records.append( { "artifact": artifact_name, "relative_path": (
                    artifact_path.relative_to(PROJECT_DIR).as_posix() ), "status": "reused", "size_bytes": (
                    artifact_size_bytes ), "size_mib": ( artifact_size_bytes / (1024 ** 2) ),
                "serialization_seconds": 0.0, } )
        print(f'Reused without modification: {artifact_path.name}')

    serialization_artifacts_df = pd.DataFrame(serialization_artifact_records)

    artifact_serialization_seconds = ( perf_counter() - artifact_serialization_start )

    print("\nSERIALIZED TRAINING ARTIFACTS")

    display(serialization_artifacts_df)

    # 2.12.17. Initial Serialized Artifact Inspection

    print("\n" + "=" * 75)
    print("INITIAL SERIALIZED ARTIFACT INSPECTION")

    # Reload the newly serialized target array.

    initial_reloaded_targets = np.load(SERIALIZED_TARGETS_PATH, mmap_mode='r', allow_pickle=False)

    # Inspect the serialized CSV headers and observation counts.

    initial_reloaded_segment_metadata_df = pd.read_csv(TRAINING_METADATA_PATH, encoding='utf-8', low_memory=False)

    initial_reloaded_recording_metadata_df = pd.read_csv( SERIALIZED_RECORDING_METADATA_PATH, encoding="utf-8",
        low_memory=False, )

    # Confirm that the existing class mapping artifact remains
    # readable and has not been rewritten.

    with CLASS_MAPPING_PATH.open('r', encoding='utf-8') as file:
        initial_reloaded_class_mapping = json.load(file)

    # Confirm that all registered artifacts exist and are nonempty.

    registered_artifact_paths = [ PROJECT_DIR / relative_path for relative_path
        in serialization_artifacts_df["relative_path"] ]

    # Perform initial checks before the complete round-trip
    # validation in the subsequent serialization cell.

    initial_serialization_checks = { "All registered artifacts exist": (
            all((path.is_file() for path in registered_artifact_paths)) ),
        "All registered artifacts are nonempty": (
            all((path.stat().st_size > 0 for path in registered_artifact_paths)) ),
        "Expected serialized target shape": ( initial_reloaded_targets.shape == expected_serialized_target_shape
        ), "Expected serialized target dtype": ( initial_reloaded_targets.dtype == np.dtype('int32') ),
        "Serialized targets are exactly preserved": (
            np.array_equal(initial_reloaded_targets, serialization_targets) ),
        "Serialized targets are read-only": ( not initial_reloaded_targets.flags.writeable ),
        "Serialized segment metadata dimensions match": (
            initial_reloaded_segment_metadata_df.shape == serialization_segment_metadata_df.shape ),
        "Serialized recording metadata dimensions match": (
            initial_reloaded_recording_metadata_df.shape == serialization_recording_metadata_df.shape ),
        "Serialized segment metadata columns match": ( initial_reloaded_segment_metadata_df.columns.tolist()
            == serialization_segment_metadata_df.columns.tolist() ),
        "Serialized recording metadata columns match": ( initial_reloaded_recording_metadata_df.columns.tolist()
            == serialization_recording_metadata_df.columns.tolist() ),
        "Serialized feature indices are preserved": ( np.array_equal(
                initial_reloaded_segment_metadata_df['feature_index'].to_numpy(), np.arange(N_EXPECTED_SEGMENTS),
            ) ), "Serialized metadata targets match target artifact": (
            np.array_equal(initial_reloaded_segment_metadata_df['class_id'].to_numpy(), initial_reloaded_targets)
        ), "Serialized class mapping is readable": (
            isinstance(initial_reloaded_class_mapping, dict) and bool(initial_reloaded_class_mapping) ),
        "Existing feature artifact was reused": (
            serialization_artifacts_df.loc[serialization_artifacts_df['artifact'].eq('log_mel_features'), 'status'].eq("reused").all()
        ), "Existing class mapping artifact was reused": (
            serialization_artifacts_df.loc[serialization_artifacts_df['artifact'].eq('class_mapping'), 'status'].eq("reused").all()
        ), "Experimental protocol remains unselected": ( EVALUATION_CONFIG['selected_protocol'] is None ), }

    initial_serialization_validation_df = pd.DataFrame( [ {'Validation check': name, 'Passed': bool(result)}
            for name, result in initial_serialization_checks.items() ] )

    display(initial_serialization_validation_df)

    failed_initial_serialization_checks = (
        initial_serialization_validation_df.loc[~initial_serialization_validation_df['Passed']] )

    if not failed_initial_serialization_checks.empty:
        display(failed_initial_serialization_checks)
        raise RuntimeError('Initial serialized artifact inspection failed.')

    print( "\nPassed initial serialization checks: " f"{initial_serialization_validation_df['Passed'].sum()}/"
        f"{len(initial_serialization_validation_df)}" )

    # 2.12.18. Initial Dataset Serialization Summary

    print("\n" + "=" * 75)
    print("INITIAL DATASET SERIALIZATION SUMMARY")

    serialization_total_bytes = int(serialization_artifacts_df['size_bytes'].sum())

    serialization_new_artifact_bytes = int(
        serialization_artifacts_df.loc[serialization_artifacts_df['status'].ne('reused'), 'size_bytes'].sum() )

    initial_dataset_serialization_summary = { "dataset_version": ( SERIALIZATION_CONFIG["dataset_version"] ),
        "registered_training_artifacts": ( len(serialization_artifacts_df) ),
        "created_artifacts": int(serialization_artifacts_df['status'].eq('created').sum()),
        "updated_artifacts": int(serialization_artifacts_df['status'].eq('updated').sum()),
        "reused_artifacts": int(serialization_artifacts_df['status'].eq('reused').sum()),
        "total_training_artifact_bytes": ( serialization_total_bytes ), "total_training_artifact_mib": (
            serialization_total_bytes / 1024 ** 2 ), "written_artifact_bytes": ( serialization_new_artifact_bytes
        ), "written_artifact_mib": ( serialization_new_artifact_bytes / 1024 ** 2 ), "serialized_recordings": (
            len(serialization_recording_metadata_df) ), "serialized_segments": (
            len(serialization_segment_metadata_df) ), "serialized_targets": ( len(serialization_targets) ),
        "serialized_acoustic_groups": ( N_ACOUSTIC_GROUPS ), "serialized_musical_genres": ( NUM_CLASSES ),
        "feature_shape": ( list(serialization_features.shape) ), "target_shape": (
            list(serialization_targets.shape) ), "feature_dtype": ( str(serialization_features.dtype) ),
        "target_dtype": ( str(serialization_targets.dtype) ),
        "pre_serialization_checks_passed": int(pre_serialization_validation_df['Passed'].sum()),
        "pre_serialization_checks_total": ( len(pre_serialization_validation_df) ),
        "initial_serialization_checks_passed": int(initial_serialization_validation_df['Passed'].sum()),
        "initial_serialization_checks_total": ( len(initial_serialization_validation_df) ),
        "historical_feature_fingerprint_verified": ( serialization_feature_sha256 == reference_feature_sha256 ),
        "normalized_dataset_generated": False, "separate_partition_arrays_generated": False,
        "normalization_parameters_fitted": False, "selected_experimental_protocol": (
            EVALUATION_CONFIG["selected_protocol"] ), "dataset_manifest_generated": False,
        "complete_round_trip_validation_completed": False, "independent_process_validation_completed": False,
        "artifact_serialization_seconds": ( artifact_serialization_seconds ),
        "initial_serialization_cell_seconds": ( perf_counter() - serialization_start_time ), }

    initial_dataset_serialization_summary_df = pd.DataFrame( initial_dataset_serialization_summary.items(),
        columns=["Metric", "Value"], )

    display(initial_dataset_serialization_summary_df)

    # Release the temporary reloaded metadata representations.
    #
    # The authoritative in-memory metadata remains available
    # for the subsequent complete round-trip validation.

    del initial_reloaded_segment_metadata_df
    del initial_reloaded_recording_metadata_df
    del initial_reloaded_targets

    print("\n" + "=" * 75)
    print("INITIAL DATASET SERIALIZATION STATUS")

    print( "\nPre-serialization checks passed: " f"{pre_serialization_validation_df['Passed'].sum()}/"
        f"{len(pre_serialization_validation_df)}" )

    print( "Initial serialization checks passed: " f"{initial_serialization_validation_df['Passed'].sum()}/"
        f"{len(initial_serialization_validation_df)}" )

    print(f'Registered training artifacts: {len(serialization_artifacts_df)}')

    print(f'Training artifact storage: {serialization_total_bytes / 1024 ** 2:.4f} MiB')

    print(f'Elapsed serialization cell time: {perf_counter() - serialization_start_time:.4f} seconds')

    print("\nNo original audio files were modified.")
    print("No original feature values were modified.")
    print("No original target values were modified.")
    print("No intermediate metadata artifacts were overwritten.")
    print("No experimental partition assignments were modified.")
    print("No normalization parameters were fitted.")
    print("No predictive models were trained.")

    print('\nInitial dataset serialization completed successfully.')

    # ---- Source notebook code cell 52 ----
    print("\n[Preprocessing stage 52]", flush=True)
    # 2.12.19. Complete Serialization Round-Trip Validation

    from pandas.api.types import ( is_bool_dtype, is_integer_dtype, is_float_dtype, )

    round_trip_start_time = perf_counter()

    print("COMPLETE SERIALIZATION ROUND-TRIP VALIDATION")

    ROUND_TRIP_CONFIG = { "floating_point_absolute_tolerance": 1e-10, "floating_point_relative_tolerance": 1e-9,
        "require_exact_integer_values": True, "require_exact_boolean_values": True,
        "require_exact_descriptive_values": True, "require_matching_missing_values": True,
        "require_exact_target_values": True, "verify_intermediate_artifact_fingerprints": True,
        "verify_historical_feature_fingerprint": True, "fit_normalization_parameters": False,
        "modify_experimental_partitions": False, }

    print("\nROUND-TRIP VALIDATION CONFIGURATION")

    display(pd.DataFrame(ROUND_TRIP_CONFIG.items(), columns=['Parameter', 'Value']))

    # 2.12.20. Reload Serialized Dataset Artifacts

    print("\n" + "=" * 75)
    print("RELOADING SERIALIZED DATASET ARTIFACTS")

    # Reload the numerical artifacts directly from disk.
    #
    # Read-only memory mapping avoids unnecessary duplication
    # of the complete feature collection in system memory.

    round_trip_features = np.load(SERIALIZED_FEATURES_PATH, mmap_mode='r', allow_pickle=False)

    round_trip_targets = np.load(SERIALIZED_TARGETS_PATH, mmap_mode='r', allow_pickle=False)

    # Reload the complete segment-level and recording-level
    # metadata independently of the in-memory references.

    round_trip_segment_metadata_df = pd.read_csv( TRAINING_METADATA_PATH, encoding="utf-8", low_memory=False,
        float_precision="round_trip", keep_default_na=False, na_values=[""], )

    round_trip_recording_metadata_df = pd.read_csv( SERIALIZED_RECORDING_METADATA_PATH, encoding="utf-8",
        low_memory=False, float_precision="round_trip", keep_default_na=False, na_values=[""], )

    # Define a utility function for loading JSON artifacts.

    def load_serialized_json(file_path):
        """
        Load a UTF-8 encoded JSON artifact.
        """
        with Path(file_path).open('r', encoding='utf-8') as file:
            return json.load(file)

    # Reload all serialized configuration artifacts.

    round_trip_class_mapping = load_serialized_json(CLASS_MAPPING_PATH)

    round_trip_preprocessing_config = load_serialized_json(SERIALIZED_PREPROCESSING_CONFIG_PATH)

    round_trip_evaluation_config = load_serialized_json(SERIALIZED_EVALUATION_CONFIG_PATH)

    round_trip_validation_summary = load_serialized_json(SERIALIZED_VALIDATION_SUMMARY_PATH)

    round_trip_artifact_summary_df = pd.DataFrame( [ { "artifact": "log_mel_features",
                "shape": str(round_trip_features.shape), "dtype": str(round_trip_features.dtype),
                "memory_mapped": isinstance(round_trip_features, np.memmap), "read_only": (
                    not round_trip_features.flags.writeable ), }, { "artifact": "classification_targets",
                "shape": str(round_trip_targets.shape), "dtype": str(round_trip_targets.dtype),
                "memory_mapped": isinstance(round_trip_targets, np.memmap), "read_only": (
                    not round_trip_targets.flags.writeable ), }, { "artifact": "training_metadata",
                "shape": str(round_trip_segment_metadata_df.shape), "dtype": "mixed", "memory_mapped": False,
                "read_only": False, }, { "artifact": "recording_metadata",
                "shape": str(round_trip_recording_metadata_df.shape), "dtype": "mixed", "memory_mapped": False,
                "read_only": False, }, ] )

    display(round_trip_artifact_summary_df)

    # 2.12.21. Complete Metadata Round-Trip Comparison

    print("\n" + "=" * 75)
    print("COMPLETE METADATA ROUND-TRIP COMPARISON")

    def compare_serialized_metadata( reference_df, reloaded_df, metadata_name, ):
        """
        Compare every serialized metadata column against its
        authoritative in-memory reference.

        Comparison rules:

        - Missing-value positions must be preserved.
        - Boolean values must match exactly.
        - Integer values must match exactly.
        - Floating-point values must match within tolerance.
        - Descriptive values must match exactly.

        CSV dtype inference differences are reported separately
        from actual semantic value differences.
        """
        if reference_df.shape != reloaded_df.shape:
            raise ValueError(f'{metadata_name}: metadata shape mismatch.')
        if ( reference_df.columns.tolist() != reloaded_df.columns.tolist() ):
            raise ValueError(f'{metadata_name}: metadata column mismatch.')
        comparison_records = []
        for column in reference_df.columns:
            reference = ( reference_df[column].reset_index(drop=True) )
            observed = ( reloaded_df[column].reset_index(drop=True) )
            reference_missing = ( reference.isna().to_numpy() )
            observed_missing = ( observed.isna().to_numpy() )

            # CSV does not distinguish an empty string from
            # a missing field by default.
            #
            # Treat empty descriptive strings as equivalent
            # to empty serialized fields and report this
            # equivalence explicitly.
            empty_string_equivalences = 0
            if ( not is_bool_dtype(reference.dtype) and not is_integer_dtype(reference.dtype)
                and not is_float_dtype(reference.dtype) ):
                reference_empty = ( reference.astype('string').eq('').fillna(False).to_numpy(dtype=bool) )
                empty_string_equivalences = int((reference_empty & observed_missing).sum())
                reference_missing = ( reference_missing | reference_empty )
            missing_mismatches = ( reference_missing != observed_missing )
            valid_positions = ( ~reference_missing & ~observed_missing )
            reference_valid = reference.loc[valid_positions]
            observed_valid = observed.loc[valid_positions]
            maximum_absolute_error = 0.0

            # Boolean metadata
            if is_bool_dtype(reference.dtype):
                comparison_method = "exact_boolean"
                boolean_mapping = {'true': True, 'false': False}
                reference_values = ( reference_valid.astype(bool).to_numpy() )
                observed_boolean_values = ( observed_valid.astype('string').str.lower().map(boolean_mapping) )
                valid_boolean_representation = ( observed_boolean_values.notna().to_numpy() )
                observed_values = ( observed_boolean_values.fillna(False).to_numpy(dtype=bool) )
                value_matches = ( valid_boolean_representation & (reference_values == observed_values) )

            # Integer metadata
            elif is_integer_dtype(reference.dtype):
                comparison_method = "exact_integer"
                observed_numeric = pd.to_numeric(observed_valid, errors='coerce')
                value_matches = ( reference_valid.eq(observed_numeric).fillna(False).to_numpy(dtype=bool) )

            # Floating-point metadata
            elif is_float_dtype(reference.dtype):
                comparison_method = ( "floating_point_tolerance" )
                reference_values = ( reference_valid.to_numpy(dtype=np.float64) )
                observed_values = ( pd.to_numeric(observed_valid, errors='coerce').to_numpy(dtype=np.float64) )
                value_matches = np.isclose( reference_values, observed_values,
                    atol=ROUND_TRIP_CONFIG['floating_point_absolute_tolerance'],
                    rtol=ROUND_TRIP_CONFIG['floating_point_relative_tolerance'], equal_nan=False, )
                finite_positions = ( np.isfinite(reference_values) & np.isfinite(observed_values) )
                if finite_positions.any():
                    maximum_absolute_error = float(
                        np.max(np.abs(reference_values[finite_positions] - observed_values[finite_positions])) )

            # Descriptive metadata
            else:
                comparison_method = ( "exact_descriptive_value" )
                value_matches = (
                    reference_valid.astype('string').eq(observed_valid.astype('string')).fillna(False).to_numpy(dtype=bool)
                )

            # Consolidate column-level comparison results
            missing_mismatch_count = int(missing_mismatches.sum())
            value_mismatch_count = int((~value_matches).sum())
            total_mismatches = ( missing_mismatch_count + value_mismatch_count )
            comparison_records.append( { "metadata": metadata_name, "column": column,
                    "reference_dtype": str(reference.dtype), "reloaded_dtype": str(observed.dtype),
                    "dtype_match": ( reference.dtype == observed.dtype ), "comparison_method": ( comparison_method
                    ), "compared_rows": len(reference), "missing_value_mismatches": ( missing_mismatch_count ),
                    "value_mismatches": ( value_mismatch_count ), "total_mismatches": ( total_mismatches ),
                    "empty_string_equivalences": ( empty_string_equivalences ), "maximum_absolute_error": (
                        maximum_absolute_error ), "all_values_match": ( total_mismatches == 0 ), } )
        return pd.DataFrame(comparison_records)

    # Compare every segment-level metadata column.

    segment_metadata_round_trip_df = ( compare_serialized_metadata( serialization_segment_metadata_df,
            round_trip_segment_metadata_df, "training_metadata", ) )

    # Compare every recording-level metadata column.

    recording_metadata_round_trip_df = ( compare_serialized_metadata( serialization_recording_metadata_df,
            round_trip_recording_metadata_df, "recording_metadata", ) )

    # Consolidate both metadata comparison reports.

    metadata_round_trip_comparison_df = pd.concat(
        [segment_metadata_round_trip_df, recording_metadata_round_trip_df], ignore_index=True, )

    metadata_round_trip_summary_df = ( metadata_round_trip_comparison_df.groupby('metadata').agg(
            compared_columns=( "column", "count", ), compared_values=( "compared_rows", "sum", ),
            matching_columns=( "all_values_match", "sum", ), matching_dtypes=( "dtype_match", "sum", ),
            missing_value_mismatches=( "missing_value_mismatches", "sum", ), value_mismatches=(
                "value_mismatches", "sum", ), total_mismatches=( "total_mismatches", "sum", ),
            empty_string_equivalences=( "empty_string_equivalences", "sum", ), maximum_absolute_error=(
                "maximum_absolute_error", "max", ), ) .reset_index() )

    print("\nMETADATA ROUND-TRIP SUMMARY")

    display(metadata_round_trip_summary_df)

    # Report dtype inference differences separately.
    #
    # A dtype inference difference is not necessarily a
    # semantic metadata discrepancy.

    metadata_dtype_differences_df = ( metadata_round_trip_comparison_df.loc[
            ~metadata_round_trip_comparison_df['dtype_match'],
            ['metadata', 'column', 'reference_dtype', 'reloaded_dtype', 'comparison_method', 'all_values_match'],
        ] )

    print("\nCSV DTYPE INFERENCE DIFFERENCES")

    if metadata_dtype_differences_df.empty:
        print('No metadata dtype inference differences detected.')

    else:
        display(metadata_dtype_differences_df)

    metadata_round_trip_anomalies_df = (
        metadata_round_trip_comparison_df.loc[~metadata_round_trip_comparison_df['all_values_match']] )

    print("\nMETADATA ROUND-TRIP ANOMALIES")

    if metadata_round_trip_anomalies_df.empty:
        print('No semantic metadata discrepancies detected.')

    else:
        display(metadata_round_trip_anomalies_df)
        raise RuntimeError('Metadata round-trip validation failed.')

    # 2.12.22. Numerical, Configuration and Partition Preservation

    print("\n" + "=" * 75)
    print("NUMERICAL AND CONFIGURATION PRESERVATION")

    def canonical_json_representation(data):
        """
        Convert an in-memory configuration into its canonical
        JSON-compatible representation.

        This accounts for legitimate serialization conversions,
        such as tuples becoming JSON arrays.
        """
        return json.loads(json.dumps(data, allow_nan=False, default=json_serialization_default))

    # Reconstruct the numerical targets using only the
    # reloaded class mapping and serialized metadata.

    reloaded_genre_to_class = ( round_trip_class_mapping['genre_to_class'] )

    round_trip_reconstructed_targets = ( round_trip_segment_metadata_df['genre'].map(reloaded_genre_to_class) )

    if round_trip_reconstructed_targets.isna().any():
        raise ValueError('Unknown genre detected in serialized metadata.')

    round_trip_reconstructed_targets = ( round_trip_reconstructed_targets.to_numpy(dtype=np.int32) )

    # Independently reconstruct the descriptive genres from
    # the serialized numerical target artifact.

    reloaded_class_to_genre = ( round_trip_class_mapping['class_to_genre'] )

    round_trip_decoded_genres = np.array(
        [reloaded_class_to_genre[str(class_id)] for class_id in round_trip_targets], dtype=str, )

    # Compare the serialized recording-level and segment-level
    # metadata independently of their in-memory references.

    round_trip_recording_reference = ( round_trip_recording_metadata_df.set_index('recording_id') )

    round_trip_relationship_columns = [ "genre", "class_id", "acoustic_group_id", "redundancy_component_id",
        "protocol_a_fold", "protocol_b_partition", "protocol_b_development_fold", "benchmark_eligible",
        *all_partition_columns, ]

    round_trip_relationship_records = []

    for column in round_trip_relationship_columns:
        expected_values = (
            round_trip_segment_metadata_df['recording_id'].map(round_trip_recording_reference[column]) )
        observed_values = ( round_trip_segment_metadata_df[column] )
        matching_values = ( expected_values.eq(observed_values).fillna(False) )
        mismatch_count = int((~matching_values).sum())
        round_trip_relationship_records.append( { "metadata_column": column, "compared_segments": (
                    len(observed_values) ), "mismatches": mismatch_count, "all_values_match": (
                    mismatch_count == 0 ), } )

    round_trip_relationship_comparison_df = pd.DataFrame(round_trip_relationship_records)

    print("\nSERIALIZED RECORDING-TO-SEGMENT CONSISTENCY")

    display(round_trip_relationship_comparison_df)

    # Validate experimental partition independence using
    # only the reloaded training metadata.

    round_trip_partition_records = []

    for partition_column in all_partition_columns:
        partition_sets = {}
        for role in ( "train", "validation", "test", ):
            role_metadata = (
                round_trip_segment_metadata_df.loc[round_trip_segment_metadata_df[partition_column].eq(role)] )
            partition_sets[role] = { "recordings": set(role_metadata['recording_id']),
                "acoustic_groups": set(role_metadata['acoustic_group_id']),
                "features": set(role_metadata['feature_index']), "classes": set(role_metadata['class_id']), }
        for role_a, role_b in combinations(('train', 'validation', 'test'), 2):
            recording_overlap = len(partition_sets[role_a]['recordings'] & partition_sets[role_b]['recordings'])
            acoustic_group_overlap = len(
                partition_sets[role_a]['acoustic_groups'] & partition_sets[role_b]['acoustic_groups'] )
            feature_overlap = len(partition_sets[role_a]['features'] & partition_sets[role_b]['features'])
            round_trip_partition_records.append( { "partition": partition_column, "role_a": role_a,
                    "role_b": role_b, "recording_overlap": ( recording_overlap ), "acoustic_group_overlap": (
                        acoustic_group_overlap ), "feature_overlap": ( feature_overlap ),
                    "all_classes_in_both_roles": ( partition_sets[role_a]['classes'] == set(range(NUM_CLASSES))
                        and partition_sets[role_b]['classes'] == set(range(NUM_CLASSES)) ),
                    "partition_independence_preserved": (
                        recording_overlap == 0 and acoustic_group_overlap == 0 and (feature_overlap == 0) ), } )

    round_trip_partition_independence_df = pd.DataFrame(round_trip_partition_records)

    print("\nSERIALIZED PARTITION INDEPENDENCE")

    display(round_trip_partition_independence_df)

    # Confirm that the fixed independent test set is
    # preserved across Protocol B and the fallback protocol.

    round_trip_independent_test_indices = set( round_trip_segment_metadata_df.loc[
            round_trip_segment_metadata_df['protocol_b_partition'].eq('test'), "feature_index", ] )

    round_trip_benchmark_indices = set( round_trip_segment_metadata_df.loc[
            round_trip_segment_metadata_df['benchmark_eligible'].eq(True), "feature_index", ] )

    round_trip_independent_test_preserved = all( set( round_trip_segment_metadata_df.loc[
                round_trip_segment_metadata_df[partition_column].eq('test'), "feature_index", ] )
        == round_trip_independent_test_indices
        for partition_column in [*[f'protocol_b_run_{run}' for run in range(1, 6)], 'fallback_partition'] )

    # Consolidate numerical, metadata, configuration,
    # and experimental partition checks.

    round_trip_checks = { "Feature dimensions preserved": (
            round_trip_features.shape == serialization_features.shape ), "Feature dtype preserved": (
            round_trip_features.dtype == serialization_features.dtype ), "Feature collection is memory-mapped": (
            isinstance(round_trip_features, np.memmap) ), "Feature collection remains read-only": (
            not round_trip_features.flags.writeable ), "Target dimensions preserved": (
            round_trip_targets.shape == serialization_targets.shape ), "Target dtype preserved": (
            round_trip_targets.dtype == serialization_targets.dtype ), "Target collection remains read-only": (
            not round_trip_targets.flags.writeable ), "Exact numerical target preservation": (
            np.array_equal(round_trip_targets, serialization_targets) ),
        "Segment metadata dimensions preserved": (
            round_trip_segment_metadata_df.shape == serialization_segment_metadata_df.shape ),
        "Recording metadata dimensions preserved": (
            round_trip_recording_metadata_df.shape == serialization_recording_metadata_df.shape ),
        "All segment metadata columns preserved": ( segment_metadata_round_trip_df['all_values_match'].all() ),
        "All recording metadata columns preserved": ( recording_metadata_round_trip_df['all_values_match'].all()
        ), "No essential metadata values are missing": (
            not round_trip_segment_metadata_df[serialization_required_columns].isna().any().any() ),
        "Feature indices remain continuous and ordered": ( np.array_equal(
                round_trip_segment_metadata_df['feature_index'].to_numpy(), np.arange(N_EXPECTED_SEGMENTS), ) ),
        "Segment identifiers remain unique": ( round_trip_segment_metadata_df['segment_id'].is_unique ),
        "Recording identifiers remain unique": ( round_trip_recording_metadata_df['recording_id'].is_unique ),
        "Recording membership remains unchanged": ( set(round_trip_segment_metadata_df['recording_id'])
            == set(round_trip_recording_metadata_df['recording_id']) ),
        "All recording-to-segment relationships preserved": (
            round_trip_relationship_comparison_df['all_values_match'].all() ),
        "Expected number of acoustic groups preserved": (
            round_trip_segment_metadata_df['acoustic_group_id'].nunique() == N_ACOUSTIC_GROUPS ),
        "Class mapping contents preserved": (
            round_trip_class_mapping == canonical_json_representation(class_mapping) ),
        "Targets reconstructed from serialized class mapping": (
            np.array_equal(round_trip_reconstructed_targets, round_trip_targets) ),
        "Descriptive labels reconstructed from targets": (
            np.array_equal(round_trip_decoded_genres, round_trip_segment_metadata_df['genre'].to_numpy(dtype=str))
        ), "Serialized metadata targets match numerical targets": (
            np.array_equal(round_trip_segment_metadata_df['class_id'].to_numpy(), round_trip_targets) ),
        "Preprocessing configuration contents preserved": (
            round_trip_preprocessing_config == canonical_json_representation(serialized_preprocessing_config) ),
        "Evaluation configuration contents preserved": (
            round_trip_evaluation_config == canonical_json_representation(serialized_evaluation_config) ),
        "Integrated validation summary preserved": (
            round_trip_validation_summary == canonical_json_representation(serialized_dataset_validation_summary)
        ), "Normalization epsilon preserved": (
            round_trip_preprocessing_config['preprocessing_config']['normalization_epsilon'] == 1e-08 ),
        "Training-only normalization strategy preserved": (
            round_trip_preprocessing_config['preprocessing_config']['normalization_fit_scope'] == 'training_only'
        ), "Stored features precede normalization": (
            round_trip_preprocessing_config['preprocessing_config']['store_before_zscore'] ),
        "Experimental protocol remains unselected": (
            round_trip_evaluation_config['evaluation_config']['selected_protocol'] is None ),
        "Expected number of partition role pairs audited": ( len(round_trip_partition_independence_df) == 33 ),
        "All serialized partitions remain independent": (
            round_trip_partition_independence_df['partition_independence_preserved'].all() ),
        "All partition roles preserve the complete vocabulary": (
            round_trip_partition_independence_df['all_classes_in_both_roles'].all() ),
        "Expected independent test feature count": ( len(round_trip_independent_test_indices) == 1390 ),
        "Independent test membership preserved": ( round_trip_independent_test_preserved ),
        "Expected benchmark feature count": ( len(round_trip_benchmark_indices) == 3150 ),
        "Benchmark excludes independent test observations": (
            not round_trip_benchmark_indices & round_trip_independent_test_indices ),
        "Integrated mandatory dataset validation passed": (
            round_trip_validation_summary['integrated_validation_summary']['all_mandatory_checks_passed'] ), }

    round_trip_validation_df = pd.DataFrame(
        [{'Validation check': name, 'Passed': bool(result)} for name, result in round_trip_checks.items()] )

    print("\nCOMPLETE ROUND-TRIP VALIDATION CHECKS")

    display(round_trip_validation_df)

    failed_round_trip_checks = ( round_trip_validation_df.loc[~round_trip_validation_df['Passed']] )

    if not failed_round_trip_checks.empty:
        display(failed_round_trip_checks)
        raise RuntimeError('Complete serialization round-trip validation failed.')

    print(f"\nPassed round-trip checks: {round_trip_validation_df['Passed'].sum()}/{len(round_trip_validation_df)}")

    # 2.12.23. Historical Artifact Integrity Verification

    print("\n" + "=" * 75)
    print("HISTORICAL ARTIFACT INTEGRITY VERIFICATION")

    # Register only the nine artifacts produced before serialization.
    # Files remaining from an earlier Section 2.12 execution are not
    # immutable preprocessing artifacts and must not enter this registry.
    historical_artifact_paths = {
        "standardized_audio": Path(PREPROCESSED_AUDIO_PATH),
        "audio_preprocessing_metadata": Path(AUDIO_PREPROCESSING_METADATA_PATH),
        "log_mel_features": Path(FEATURES_PATH),
        "class_mapping.json": PROCESSED_DIR / "class_mapping.json",
        "feature_extraction_metadata.csv": PROCESSED_DIR / "feature_extraction_metadata.csv",
        "feature_extraction_summary.json": PROCESSED_DIR / "feature_extraction_summary.json",
        "label_encoding_summary.json": PROCESSED_DIR / "label_encoding_summary.json",
        "normalization_strategy_summary.json": PROCESSED_DIR / "normalization_strategy_summary.json",
        "segment_metadata.csv": PROCESSED_DIR / "segment_metadata.csv",
    }

    # Restrict the existing reference fingerprints to the intended
    # preprocessing artifacts. Never recompute the reference hashes here.
    # This also supports a current session in which Section 2.11 included
    # files left over from an earlier serialization run.
    expected_historical_paths = {
        path.relative_to(PROJECT_DIR).as_posix()
        for path in historical_artifact_paths.values()
    }

    historical_preprocessing_fingerprints_df = file_fingerprint_df.loc[
        file_fingerprint_df["relative_path"].isin(expected_historical_paths)
    ].copy()

    observed_historical_paths = set(historical_preprocessing_fingerprints_df["relative_path"])
    if (observed_historical_paths != expected_historical_paths
            or len(historical_preprocessing_fingerprints_df) != len(expected_historical_paths)):
        raise RuntimeError(
            "Missing or duplicate historical preprocessing fingerprint records. "
            f"Missing paths: {sorted(expected_historical_paths - observed_historical_paths)}"
        )

    if not historical_preprocessing_fingerprints_df["unchanged_during_hashing"].all():
        raise RuntimeError("A historical preprocessing artifact changed during reference hashing.")

    excluded_serialization_records = file_fingerprint_df.loc[
        ~file_fingerprint_df["relative_path"].isin(expected_historical_paths), "relative_path"
    ].tolist()
    print(f"Historical preprocessing artifacts: {len(historical_preprocessing_fingerprints_df)}")
    if excluded_serialization_records:
        print("Non-preprocessing reference records excluded from historical verification:")
        for relative_path in excluded_serialization_records:
            print(f"  {relative_path}")

    # Verify every intended preprocessing artifact against its original
    # Section 2.11 fingerprint and size. Any mismatch remains fatal.
    historical_artifact_verification_records = []

    historical_fingerprint_start = perf_counter()

    for artifact in progress_bar( historical_preprocessing_fingerprints_df.to_dict("records"),
        desc="Verifying historical artifact fingerprints", ):
        artifact_path = ( PROJECT_DIR / artifact['relative_path'] )
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        initial_stat = artifact_path.stat()
        current_sha256 = calculate_artifact_sha256(artifact_path)
        final_stat = artifact_path.stat()
        historical_artifact_verification_records.append( { "artifact": artifact["artifact"], "relative_path": (
                    artifact["relative_path"] ), "reference_sha256": ( artifact["sha256"] ), "current_sha256": (
                    current_sha256 ), "fingerprint_matches": ( current_sha256 == artifact['sha256'] ),
                "size_matches": ( final_stat.st_size == artifact['size_bytes'] ), "unchanged_during_hashing": (
                    initial_stat.st_size == final_stat.st_size
                    and initial_stat.st_mtime_ns == final_stat.st_mtime_ns ), } )

    historical_artifact_verification_df = pd.DataFrame(historical_artifact_verification_records)

    display( historical_artifact_verification_df[
            ['artifact', 'fingerprint_matches', 'size_matches', 'unchanged_during_hashing'] ] )

    historical_artifacts_preserved = bool(
        historical_artifact_verification_df[['fingerprint_matches', 'size_matches', 'unchanged_during_hashing']].all().all()
    )

    if not historical_artifacts_preserved:
        display(historical_artifact_verification_df)
        raise RuntimeError('A previously validated artifact has changed.')

    historical_fingerprint_seconds = ( perf_counter() - historical_fingerprint_start )

    print( "\nHistorical artifact fingerprints preserved: "
        f"{historical_artifact_verification_df['fingerprint_matches'].sum()}/"
        f"{len(historical_artifact_verification_df)}" )

    # 2.12.24. Final Artifact Fingerprinting and Manifest Preparation

    print("\n" + "=" * 75)
    print("FINAL ARTIFACT FINGERPRINTING")

    # Update the validation summary before calculating its
    # final fingerprint.
    #
    # Independent-process validation remains pending.

    serialized_dataset_validation_summary['serialization_round_trip_completed'] = True

    serialized_dataset_validation_summary['serialization_round_trip_summary'] = {
        "passed_checks": int(round_trip_validation_df['Passed'].sum()),
        "total_checks": len(round_trip_validation_df),
        "compared_metadata_columns": len(metadata_round_trip_comparison_df),
        "compared_metadata_values": int(metadata_round_trip_comparison_df['compared_rows'].sum()),
        "metadata_value_mismatches": int(metadata_round_trip_comparison_df['total_mismatches'].sum()),
        "historical_artifacts_preserved": ( historical_artifacts_preserved ),
        "historical_artifacts_verified": len(historical_artifact_verification_df),
        "independent_process_validation_completed": False, }

    write_json_atomically(serialized_dataset_validation_summary, SERIALIZED_VALIDATION_SUMMARY_PATH)

    # Define the roles of the final dataset artifacts.

    training_artifact_roles = { "classification_targets": ( "classification_targets" ), "training_metadata": (
            "segment_level_training_metadata" ), "recording_metadata": ( "recording_level_reference_metadata" ),
        "preprocessing_configuration": ( "deterministic_preprocessing_configuration" ),
        "evaluation_configuration": ( "experimental_protocol_configuration" ), "dataset_validation_summary": (
            "dataset_integrity_documentation" ), "log_mel_features": ( "unnormalized_log_mel_features" ),
        "class_mapping": ( "deterministic_class_encoding" ), }

    # All eight artifacts constitute the validated portable
    # dataset package.
    #
    # Some artifacts are primarily used for auditing rather
    # than direct numerical model input.

    manifest_artifact_registry = {}

    for artifact in serialization_artifacts_df.to_dict('records'):
        relative_path = artifact['relative_path']
        manifest_artifact_registry[relative_path] = { "artifact": artifact["artifact"],
            "relative_path": relative_path, "category": "training_package",
            "role": training_artifact_roles[artifact['artifact']], "required_for_validated_package": True, }

    # Register the intermediate artifacts without duplicating
    # features or class mapping entries.

    for artifact in historical_preprocessing_fingerprints_df.to_dict('records'):
        relative_path = artifact['relative_path']
        if relative_path not in manifest_artifact_registry:
            manifest_artifact_registry[relative_path] = { "artifact": artifact['artifact'],
                "relative_path": relative_path, "category": "preprocessing_audit", "role": (
                    "intermediate_preprocessing_artifact" ), "required_for_validated_package": False, }

    # Reuse fingerprints that were independently recalculated
    # during the historical artifact verification.

    historical_fingerprint_lookup = (
        historical_artifact_verification_df.set_index('relative_path')['current_sha256'].to_dict() )

    final_artifact_records = []

    final_fingerprint_start = perf_counter()

    for artifact in progress_bar( list(manifest_artifact_registry.values()),
        desc="Preparing final artifact fingerprints", ):
        artifact_path = ( PROJECT_DIR / artifact['relative_path'] )
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        initial_stat = artifact_path.stat()
        if ( artifact['relative_path'] in historical_fingerprint_lookup ):
            artifact_sha256 = ( historical_fingerprint_lookup[artifact['relative_path']] )
            fingerprint_source = ( "verified_historical_artifact" )
        else:
            artifact_sha256 = ( calculate_artifact_sha256(artifact_path) )
            fingerprint_source = ( "new_serialized_artifact" )
        final_stat = artifact_path.stat()
        unchanged_during_inspection = (
            initial_stat.st_size == final_stat.st_size and initial_stat.st_mtime_ns == final_stat.st_mtime_ns )
        if not unchanged_during_inspection:
            raise RuntimeError(f'Artifact changed during inspection: {artifact_path}')
        final_artifact_records.append( { **artifact, "size_bytes": ( final_stat.st_size ),
                "sha256": artifact_sha256, "fingerprint_source": ( fingerprint_source ), } )

    final_artifact_fingerprint_df = pd.DataFrame(final_artifact_records)

    final_artifact_fingerprint_df['size_mib'] = ( final_artifact_fingerprint_df['size_bytes'] / 1024 ** 2 )

    print("\nFINAL DATASET ARTIFACT REGISTRY")

    display( final_artifact_fingerprint_df[ [ "artifact", "category", "size_bytes", "size_mib",
                "fingerprint_source", "required_for_validated_package", ] ] )

    # Calculate storage requirements without counting
    # duplicated artifact paths.

    training_package_mask = ( final_artifact_fingerprint_df['category'].eq('training_package') )

    final_training_package_bytes = int(final_artifact_fingerprint_df.loc[training_package_mask, 'size_bytes'].sum())

    final_audit_artifact_bytes = int(final_artifact_fingerprint_df.loc[~training_package_mask, 'size_bytes'].sum())

    final_registered_artifact_bytes = int(final_artifact_fingerprint_df['size_bytes'].sum())

    # Generate the portable dataset manifest.
    #
    # Paths are relative to the project root.
    #
    # The manifest is not included in its own artifact
    # fingerprint registry.

    dataset_manifest = { "manifest_schema_version": ( SERIALIZATION_CONFIG['manifest_schema_version'] ),
        "dataset_version": ( SERIALIZATION_CONFIG['dataset_version'] ), "dataset_description": (
            "Validated musical genre classification dataset " "derived from the provided audio recordings." ),
        "created_at_utc": ( datetime.now(timezone.utc).isoformat() ), "path_reference": "project_root",
        "dataset": { "recordings": ( N_CURATED_RECORDINGS ), "acoustic_groups": ( N_ACOUSTIC_GROUPS ),
            "segments": ( N_EXPECTED_SEGMENTS ), "segments_per_recording": ( SEGMENTS_PER_RECORDING ),
            "num_classes": NUM_CLASSES, "classes": ( list(round_trip_class_mapping['classes']) ),
            "feature_shape": ( list(round_trip_features.shape) ), "feature_dtype": (
                str(round_trip_features.dtype) ), "target_shape": ( list(round_trip_targets.shape) ),
            "target_dtype": ( str(round_trip_targets.dtype) ), "training_metadata_shape": (
                list(round_trip_segment_metadata_df.shape) ), "recording_metadata_shape": (
                list(round_trip_recording_metadata_df.shape) ), }, "normalization": { "method": "global_zscore",
            "fit_scope": "training_only", "epsilon": ( PREPROCESSING_CONFIG['normalization_epsilon'] ),
            "stored_features_normalized": False, "parameters_fitted": False, }, "evaluation": {
            "selected_protocol": ( EVALUATION_CONFIG['selected_protocol'] ), "protocol_selection_pending": True,
            "candidate_partition_columns": ( list(all_partition_columns) ), "independent_test_recordings": 139,
            "independent_test_segments": ( len(round_trip_independent_test_indices) ),
            "benchmark_recordings": 315, "benchmark_segments": ( len(round_trip_benchmark_indices) ), },
        "validation": { "integrated_dataset_validation_passed": True,
            "integrated_mandatory_checks_passed": int(final_dataset_validation_summary['mandatory_checks_passed']),
            "integrated_mandatory_checks_total": int(final_dataset_validation_summary['mandatory_checks_total']),
            "serialization_round_trip_passed": True,
            "serialization_round_trip_checks_passed": int(round_trip_validation_df['Passed'].sum()),
            "serialization_round_trip_checks_total": ( len(round_trip_validation_df) ),
            "historical_artifacts_preserved": ( historical_artifacts_preserved ),
            "independent_process_validation_completed": False, }, "storage": {
            "training_package_artifacts": int(training_package_mask.sum()),
            "preprocessing_audit_artifacts": int((~training_package_mask).sum()), "total_registered_artifacts": (
                len(final_artifact_fingerprint_df) ), "training_package_bytes": ( final_training_package_bytes ),
            "preprocessing_audit_bytes": ( final_audit_artifact_bytes ), "total_registered_artifact_bytes": (
                final_registered_artifact_bytes ), "manifest_size_included": False, },
        "fingerprint_algorithm": "sha256", "artifacts": final_artifact_records, }

    # 2.12.25. Dataset Manifest Serialization and Validation

    print("\n" + "=" * 75)
    print("DATASET MANIFEST SERIALIZATION")

    write_json_atomically(dataset_manifest, DATASET_MANIFEST_PATH)

    reloaded_dataset_manifest = ( load_serialized_json(DATASET_MANIFEST_PATH) )

    # Confirm that every manifest path is relative and remains
    # within the project directory.

    manifest_paths_valid = True

    for artifact in reloaded_dataset_manifest['artifacts']:
        relative_path = Path(artifact['relative_path'])
        resolved_path = (PROJECT_DIR / relative_path).resolve()
        if ( relative_path.is_absolute() or not resolved_path.is_relative_to(PROJECT_DIR.resolve()) ):
            manifest_paths_valid = False
            break

    # Confirm that all fingerprint representations contain
    # exactly 64 hexadecimal characters.

    manifest_fingerprints_valid = all(
        len(artifact['sha256']) == 64 and all((character in '0123456789abcdef' for character in artifact['sha256']))
        for artifact in reloaded_dataset_manifest['artifacts'] )

    manifest_registered_paths = [artifact['relative_path'] for artifact in reloaded_dataset_manifest['artifacts']]

    # Confirm that every registered artifact still has
    # the expected storage size.

    manifest_artifact_sizes_match = all(
        (PROJECT_DIR / artifact['relative_path']).stat().st_size == artifact['size_bytes']
        for artifact in reloaded_dataset_manifest['artifacts'] )

    # Retrieve the feature fingerprint from the manifest.

    manifest_feature_sha256 = next( artifact["sha256"] for artifact in reloaded_dataset_manifest['artifacts']
        if artifact['artifact'] == 'log_mel_features' )

    manifest_checks = { "Dataset manifest exists": ( DATASET_MANIFEST_PATH.is_file() ),
        "Dataset manifest is nonempty": ( DATASET_MANIFEST_PATH.stat().st_size > 0 ),
        "Manifest contents survive JSON round-trip": (
            reloaded_dataset_manifest == canonical_json_representation(dataset_manifest) ),
        "Dataset version preserved": (
            reloaded_dataset_manifest['dataset_version'] == SERIALIZATION_CONFIG['dataset_version'] ),
        "Manifest artifact paths are relative and safe": ( manifest_paths_valid ),
        "Manifest artifact paths are unique": (
            len(manifest_registered_paths) == len(set(manifest_registered_paths)) ),
        "Expected training package artifact count": ( training_package_mask.sum() == 8 ),
        "Expected preprocessing audit artifact count": ( (~training_package_mask).sum() == 7 ),
        "Expected total registered artifact count": ( len(final_artifact_fingerprint_df) == 15 ),
        "All manifest artifacts exist": (
            all(((PROJECT_DIR / relative_path).is_file() for relative_path in manifest_registered_paths)) ),
        "All registered artifacts have expected sizes": ( manifest_artifact_sizes_match ),
        "All SHA-256 representations are valid": ( manifest_fingerprints_valid ),
        "Historical feature fingerprint preserved": ( manifest_feature_sha256 == reference_feature_sha256 ),
        "All historical artifacts remain unchanged": ( historical_artifacts_preserved ),
        "Storage accounting is internally consistent": (
            final_training_package_bytes + final_audit_artifact_bytes == final_registered_artifact_bytes ),
        "Manifest excludes its own fingerprint": (
            DATASET_MANIFEST_PATH.relative_to(PROJECT_DIR).as_posix() not in manifest_registered_paths ),
        "Manifest preserves unnormalized feature status": (
            not reloaded_dataset_manifest['normalization']['stored_features_normalized'] ),
        "Manifest preserves unselected protocol status": (
            reloaded_dataset_manifest['evaluation']['selected_protocol'] is None ),
        "Manifest records successful round-trip validation": (
            reloaded_dataset_manifest['validation']['serialization_round_trip_passed'] ),
        "Independent-process validation remains pending": (
            not reloaded_dataset_manifest['validation']['independent_process_validation_completed'] ), }

    manifest_validation_df = pd.DataFrame(
        [{'Validation check': name, 'Passed': bool(result)} for name, result in manifest_checks.items()] )

    display(manifest_validation_df)

    failed_manifest_checks = ( manifest_validation_df.loc[~manifest_validation_df['Passed']] )

    if not failed_manifest_checks.empty:
        display(failed_manifest_checks)
        raise RuntimeError('Dataset manifest validation failed.')

    # Calculate an external fingerprint of the manifest.
    #
    # This fingerprint is not written into the manifest itself.

    dataset_manifest_sha256 = ( calculate_artifact_sha256(DATASET_MANIFEST_PATH) )

    final_fingerprint_seconds = ( perf_counter() - final_fingerprint_start )

    # 2.12.26. Intermediate Consolidated Serialization Results

    print("\n" + "=" * 75)
    print("CONSOLIDATED SERIALIZATION RESULTS")

    serialization_validation_stages = [ ( "Pre-serialization integrity", pre_serialization_validation_df, ), (
            "Initial serialized artifact inspection", initial_serialization_validation_df, ), (
            "Complete serialization round-trip", round_trip_validation_df, ), ( "Dataset manifest validation",
            manifest_validation_df, ), ]

    serialization_validation_overview_df = pd.DataFrame( [ { "validation_stage": stage_name,
                "passed_checks": int(stage_df['Passed'].sum()), "total_checks": len(stage_df),
                "all_checks_passed": bool(stage_df['Passed'].all()), } for stage_name, stage_df
            in serialization_validation_stages ] )

    display(serialization_validation_overview_df)

    serialization_round_trip_summary = { "dataset_version": ( SERIALIZATION_CONFIG['dataset_version'] ),
        "compared_segment_metadata_columns": len(segment_metadata_round_trip_df),
        "compared_recording_metadata_columns": len(recording_metadata_round_trip_df),
        "total_compared_metadata_columns": len(metadata_round_trip_comparison_df),
        "total_compared_metadata_values": int(metadata_round_trip_comparison_df['compared_rows'].sum()),
        "metadata_value_mismatches": int(metadata_round_trip_comparison_df['total_mismatches'].sum()),
        "metadata_dtype_differences": len(metadata_dtype_differences_df),
        "empty_string_equivalences": int(metadata_round_trip_comparison_df['empty_string_equivalences'].sum()),
        "maximum_metadata_absolute_error": float(metadata_round_trip_comparison_df['maximum_absolute_error'].max()),
        "recording_to_segment_relationship_mismatches": int(
            round_trip_relationship_comparison_df['mismatches'].sum() ),
        "audited_partition_role_pairs": len(round_trip_partition_independence_df),
        "recording_overlap_occurrences": int(round_trip_partition_independence_df['recording_overlap'].sum()),
        "acoustic_group_overlap_occurrences": int(
            round_trip_partition_independence_df['acoustic_group_overlap'].sum() ),
        "feature_overlap_occurrences": int(round_trip_partition_independence_df['feature_overlap'].sum()),
        "historical_artifacts_verified": len(historical_artifact_verification_df),
        "historical_artifacts_preserved": ( historical_artifacts_preserved ),
        "training_package_artifacts": int(training_package_mask.sum()),
        "preprocessing_audit_artifacts": int((~training_package_mask).sum()),
        "total_registered_artifacts": len(final_artifact_fingerprint_df), "training_package_mib": (
            final_training_package_bytes / 1024 ** 2 ), "preprocessing_audit_mib": (
            final_audit_artifact_bytes / 1024 ** 2 ), "total_registered_artifact_mib": (
            final_registered_artifact_bytes / 1024 ** 2 ), "dataset_manifest_bytes": (
            DATASET_MANIFEST_PATH.stat().st_size ), "dataset_manifest_generated": True,
        "dataset_manifest_sha256": ( dataset_manifest_sha256 ), "complete_round_trip_validation_completed": True,
        "independent_process_validation_completed": False,
        "serialization_checks_passed": int(serialization_validation_overview_df['passed_checks'].sum()),
        "serialization_checks_total": int(serialization_validation_overview_df['total_checks'].sum()),
        "normalization_parameters_fitted": False, "selected_experimental_protocol": (
            EVALUATION_CONFIG['selected_protocol'] ), "historical_fingerprint_seconds": (
            historical_fingerprint_seconds ), "final_fingerprint_and_manifest_seconds": (
            final_fingerprint_seconds ), "round_trip_cell_seconds": ( perf_counter() - round_trip_start_time ), }

    serialization_round_trip_summary_df = pd.DataFrame( serialization_round_trip_summary.items(),
        columns=["Metric", "Value"], )

    display(serialization_round_trip_summary_df)

    # Release the target memory mapping.
    #
    # This avoids unnecessary open file handles when the
    # dataset is subsequently inspected by another process.

    del round_trip_targets

    print("\n" + "=" * 75)
    print("DATASET MANIFEST AND ROUND-TRIP VALIDATION STATUS")

    print( "\nComplete round-trip checks passed: " f"{round_trip_validation_df['Passed'].sum()}/"
        f"{len(round_trip_validation_df)}" )

    print( "Manifest validation checks passed: " f"{manifest_validation_df['Passed'].sum()}/"
        f"{len(manifest_validation_df)}" )

    print( "Historical artifacts preserved: "
        f"{historical_artifact_verification_df['fingerprint_matches'].sum()}/"
        f"{len(historical_artifact_verification_df)}" )

    print('Dataset manifest:', DATASET_MANIFEST_PATH)

    print('Dataset manifest SHA-256:', dataset_manifest_sha256)

    print(f'Elapsed round-trip validation time: {perf_counter() - round_trip_start_time:.4f} seconds')

    print("\nNo original audio files were modified.")
    print("No original feature values were modified.")
    print("No original target values were modified.")
    print("No intermediate preprocessing artifacts were modified.")
    print("No experimental partition assignments were modified.")
    print("No normalization parameters were fitted.")
    print("No predictive models were trained.")

    print('\nDataset manifest generation and complete serialization round-trip validation completed successfully.')

    # ---- Source notebook code cell 53 ----
    print("\n[Preprocessing stage 53]", flush=True)
    # 2.12.27. Independent Python Process Validation Configuration

    import subprocess

    independent_validation_start = perf_counter()

    print("INDEPENDENT PYTHON PROCESS VALIDATION")

    INDEPENDENT_VALIDATION_CONFIG = { "python_executable": sys.executable, "timeout_seconds": 180,
        "verify_training_artifact_fingerprints": True, "require_preprocessing_audit_artifacts": False,
        "use_read_only_memory_mapping": True, "require_notebook_variables": False,
        "fit_normalization_parameters": False, "train_predictive_models": False,
        "modify_experimental_partitions": False, }

    display(pd.DataFrame(INDEPENDENT_VALIDATION_CONFIG.items(), columns=['Parameter', 'Value']))

    # Display small floating-point tolerances using scientific
    # notation rather than the default Pandas representation.

    print(f"\nAbsolute CSV comparison tolerance: {ROUND_TRIP_CONFIG['floating_point_absolute_tolerance']:.1e}")

    print(f"Relative CSV comparison tolerance: {ROUND_TRIP_CONFIG['floating_point_relative_tolerance']:.1e}")

    # 2.12.28. Define the Independent Dataset Validation Program

    # This program will execute in a separate Python process.
    #
    # It cannot access the variables, functions, DataFrames,
    # or memory-mapped arrays defined in the current notebook.
    #
    # All dataset information must be obtained from the
    # serialized manifest and registered training artifacts.

    # The standalone validator receives the project root and manifest path.

    # 2.12.29. Execute the Independent Python Process

    print("\n" + "=" * 75)
    print("EXECUTING INDEPENDENT PYTHON PROCESS")

    # Start a fresh Python process using the same interpreter.
    # Normal package discovery is retained because NumPy is available
    # through the user site-packages directory in the current environment.
    # The child process has independent memory and notebook state.
    # This is not a clean-environment or isolated-import validation.

    independent_process = subprocess.run( [ sys.executable, str(PROJECT_DIR / "src" / "validate_dataset.py"),
            str(PROJECT_DIR), str(DATASET_MANIFEST_PATH), ], cwd=str(PROJECT_DIR), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=INDEPENDENT_VALIDATION_CONFIG['timeout_seconds'], check=False,
    )

    print('Independent process return code:', independent_process.returncode)

    if independent_process.stderr.strip():
        print("\nINDEPENDENT PROCESS STDERR")
        print(independent_process.stderr)

    # Report subprocess failures directly when no JSON report was produced.
    # A nonzero exit code with a structured report is handled below so that
    # failed validation checks can still be displayed.

    if not independent_process.stdout.strip():
        raise RuntimeError( "The independent Python process produced no JSON report.\n"
            f"Return code: {independent_process.returncode}\n" f"STDERR:\n{independent_process.stderr}" )

    try:
        independent_validation_report = json.loads(independent_process.stdout)

    except json.JSONDecodeError as error:
        print(independent_process.stdout)
        raise RuntimeError( "The independent process did not return " "a valid JSON validation report.\n"
            f"Return code: {independent_process.returncode}\n" f"STDERR:\n{independent_process.stderr}"
        ) from error

    independent_validation_df = pd.DataFrame(independent_validation_report['checks'])

    independent_fingerprint_df = pd.DataFrame(independent_validation_report['artifact_fingerprints'])

    independent_partition_audit_df = pd.DataFrame(independent_validation_report['partition_audit'])

    print("\nINDEPENDENT PROCESS ARTIFACT VERIFICATION")

    display(independent_fingerprint_df)

    print("\nINDEPENDENT PROCESS PARTITION AUDIT")

    display(independent_partition_audit_df)

    print("\nINDEPENDENT PROCESS VALIDATION CHECKS")

    display(independent_validation_df)

    # Confirm that the subprocess is genuinely independent
    # of the current notebook process.

    independent_process_confirmed = ( independent_validation_report['process_id'] != os.getpid() )

    independent_process_passed = ( independent_process.returncode == 0 and independent_process_confirmed
        and independent_validation_report['all_checks_passed'] and independent_validation_df["Passed"].all() )

    if not independent_process_passed:
        display(independent_validation_df.loc[~independent_validation_df['Passed']])
        raise RuntimeError('Independent Python process validation failed.')

    independent_process_summary = { key: value for key, value in independent_validation_report.items()
        if key not in {'checks', 'artifact_fingerprints', 'partition_audit'} }

    independent_process_summary['preprocessing_process_id'] = os.getpid()

    independent_process_summary['separate_process_confirmed'] = independent_process_confirmed

    print("\nINDEPENDENT PROCESS SUMMARY")

    display(pd.DataFrame(independent_process_summary.items(), columns=['Metric', 'Value']))

    # 2.12.30. Finalize the Validation Summary and Dataset Manifest

    print("\n" + "=" * 75)
    print("FINALIZING DATASET VALIDATION DOCUMENTATION")

    # Preserve the previous manifest fingerprint for auditing.
    #
    # The manifest fingerprint is expected to change because
    # the validation status is being updated.

    previous_manifest_sha256 = calculate_artifact_sha256(DATASET_MANIFEST_PATH)

    # Update the serialized validation summary.

    serialized_dataset_validation_summary['serialization_round_trip_summary']["independent_process_validation_completed"] = True

    serialized_dataset_validation_summary['independent_process_validation_completed'] = True

    serialized_dataset_validation_summary['independent_process_validation_summary'] = independent_process_summary

    write_json_atomically(serialized_dataset_validation_summary, SERIALIZED_VALIDATION_SUMMARY_PATH)

    # Recalculate the updated validation summary fingerprint.
    #
    # This is essential because modifying a registered artifact
    # invalidates its previously recorded SHA-256 fingerprint.

    updated_validation_summary_sha256 = ( calculate_artifact_sha256(SERIALIZED_VALIDATION_SUMMARY_PATH) )

    updated_validation_summary_bytes = ( SERIALIZED_VALIDATION_SUMMARY_PATH.stat().st_size )

    # Reload the manifest and update the corresponding
    # artifact registry entry.

    dataset_manifest = load_serialized_json(DATASET_MANIFEST_PATH)

    updated_manifest_entries = 0

    for artifact in dataset_manifest["artifacts"]:
        if artifact["artifact"] == "dataset_validation_summary":
            artifact["sha256"] = ( updated_validation_summary_sha256 )
            artifact["size_bytes"] = ( updated_validation_summary_bytes )
            artifact["fingerprint_source"] = ( "finalized_validation_summary" )
            updated_manifest_entries += 1

    if updated_manifest_entries != 1:
        raise RuntimeError('Expected exactly one validation summary entry in the dataset manifest.')

    # Update the manifest validation status.

    dataset_manifest['validation']['independent_process_validation_completed'] = True

    dataset_manifest['validation']['independent_process_validation_passed'] = True

    dataset_manifest['validation']['independent_process_checks_passed'] = independent_validation_report["passed_checks"]

    dataset_manifest['validation']['independent_process_checks_total'] = independent_validation_report["total_checks"]

    dataset_manifest['validation']['independent_process_required_artifacts_verified'] = independent_validation_report['required_artifacts_verified']

    dataset_manifest['validation']['independent_process_partition_pairs_audited'] = independent_validation_report['partition_role_pairs_audited']

    dataset_manifest['validation']['ready_for_model_training'] = True

    dataset_manifest["finalized_at_utc"] = ( datetime.now(timezone.utc).isoformat() )

    # Recalculate storage accounting after updating the
    # validation summary artifact.

    final_training_package_bytes = sum( artifact["size_bytes"] for artifact in dataset_manifest["artifacts"]
        if artifact["required_for_validated_package"] )

    final_audit_artifact_bytes = sum( artifact["size_bytes"] for artifact in dataset_manifest["artifacts"]
        if not artifact["required_for_validated_package"] )

    final_registered_artifact_bytes = ( final_training_package_bytes + final_audit_artifact_bytes )

    dataset_manifest['storage']['training_package_bytes'] = final_training_package_bytes

    dataset_manifest['storage']['preprocessing_audit_bytes'] = final_audit_artifact_bytes

    dataset_manifest['storage']['total_registered_artifact_bytes'] = final_registered_artifact_bytes

    # Serialize the finalized manifest.

    write_json_atomically(dataset_manifest, DATASET_MANIFEST_PATH)

    # Reload both updated JSON artifacts.

    finalized_dataset_manifest = load_serialized_json(DATASET_MANIFEST_PATH)

    finalized_validation_summary = load_serialized_json(SERIALIZED_VALIDATION_SUMMARY_PATH)

    # Verify all registered artifact fingerprints after
    # finalizing the documentation.
    #
    # Unlike the portable-package subprocess validation,
    # this local verification includes the audit artifacts.

    final_integrity_records = []

    for artifact in progress_bar( finalized_dataset_manifest["artifacts"],
        desc="Verifying finalized dataset artifacts", ):
        artifact_path = ( PROJECT_DIR / artifact["relative_path"] )
        initial_stat = artifact_path.stat()
        observed_sha256 = calculate_artifact_sha256(artifact_path)
        final_stat = artifact_path.stat()
        final_integrity_records.append({ "artifact": artifact["artifact"], "category": artifact["category"],
            "fingerprint_matches": ( observed_sha256 == artifact["sha256"] ), "size_matches": (
                final_stat.st_size == artifact["size_bytes"] ), "unchanged_during_hashing": (
                initial_stat.st_size == final_stat.st_size and initial_stat.st_mtime_ns == final_stat.st_mtime_ns
            ), })

    final_integrity_verification_df = pd.DataFrame(final_integrity_records)

    print("\nFINALIZED ARTIFACT INTEGRITY")

    display(final_integrity_verification_df)

    # Refresh the in-memory artifact registry to prevent
    # stale fingerprints or file sizes in subsequent sections.

    final_artifact_fingerprint_df = pd.DataFrame(finalized_dataset_manifest['artifacts'])

    final_artifact_fingerprint_df["size_mib"] = ( final_artifact_fingerprint_df['size_bytes'] / 1024 ** 2 )

    # Calculate the external fingerprint of the final manifest.

    dataset_manifest_sha256 = calculate_artifact_sha256(DATASET_MANIFEST_PATH)

    # Retrieve the unchanged feature fingerprint.

    finalized_feature_sha256 = next( artifact["sha256"] for artifact in finalized_dataset_manifest["artifacts"]
        if artifact["artifact"] == "log_mel_features" )

    # Consolidate finalization checks.

    finalization_checks = { "Independent Python process confirmed": ( independent_process_confirmed ),
        "Independent Python process completed successfully": ( independent_process.returncode == 0 ),
        "All independent validation checks passed": ( independent_validation_df["Passed"].all() ),
        "All required training artifacts independently verified": (
            len(independent_fingerprint_df) == 8 and independent_fingerprint_df['fingerprint_matches'].all() ),
        "Expected final registered artifact count": ( len(final_integrity_verification_df) == 15 ),
        "All final registered artifact fingerprints match": (
            final_integrity_verification_df['fingerprint_matches'].all() ),
        "All final registered artifact sizes match": ( final_integrity_verification_df['size_matches'].all() ),
        "No registered artifacts changed during final hashing": (
            final_integrity_verification_df['unchanged_during_hashing'].all() ),
        "Finalized validation summary records independent success": (
            finalized_validation_summary['independent_process_validation_completed'] ),
        "Finalized manifest records independent success": (
            finalized_dataset_manifest['validation']['independent_process_validation_passed'] ),
        "Finalized manifest records training readiness": (
            finalized_dataset_manifest['validation']['ready_for_model_training'] ),
        "Finalized manifest preserves dataset version": (
            finalized_dataset_manifest['dataset_version'] == SERIALIZATION_CONFIG['dataset_version'] ),
        "Historical feature fingerprint remains unchanged": ( finalized_feature_sha256 == reference_feature_sha256
        ), "Final manifest fingerprint reflects documentation update": (
            dataset_manifest_sha256 != previous_manifest_sha256 ), "Final storage accounting is consistent": (
            finalized_dataset_manifest['storage']['total_registered_artifact_bytes']
            == int(final_artifact_fingerprint_df['size_bytes'].sum()) ),
        "Finalized manifest preserves unnormalized feature status": (
            not finalized_dataset_manifest['normalization']['stored_features_normalized'] ),
        "Normalization parameters remain unfitted": (
            not finalized_dataset_manifest['normalization']['parameters_fitted'] ),
        "Experimental protocol remains unselected": (
            finalized_dataset_manifest['evaluation']['selected_protocol'] is None ), }

    finalization_validation_df = pd.DataFrame(
        [{'Validation check': name, 'Passed': bool(result)} for name, result in finalization_checks.items()] )

    print("\nFINAL DATASET DOCUMENTATION VALIDATION")

    display(finalization_validation_df)

    if not finalization_validation_df["Passed"].all():
        display(finalization_validation_df.loc[~finalization_validation_df['Passed']])
        raise RuntimeError('Final dataset documentation validation failed.')

    # 2.12.31. Consolidated Dataset Serialization Results

    print("\n" + "=" * 75)
    print("FINAL DATASET SERIALIZATION RESULTS")

    final_serialization_validation_stages = [ ( "Pre-serialization integrity", pre_serialization_validation_df, ),
        ( "Initial serialized artifact inspection", initial_serialization_validation_df, ), (
            "Complete serialization round-trip", round_trip_validation_df, ), (
            "Initial dataset manifest validation", manifest_validation_df, ), (
            "Independent Python process validation", independent_validation_df, ), (
            "Final dataset documentation validation", finalization_validation_df, ), ]

    final_serialization_validation_df = pd.DataFrame( [ { "validation_stage": stage_name,
                "passed_checks": int(stage_df['Passed'].sum()), "total_checks": len(stage_df),
                "all_checks_passed": bool(stage_df['Passed'].all()), } for stage_name, stage_df
            in final_serialization_validation_stages ] )

    display(final_serialization_validation_df)

    # Update the previous round-trip summary with the
    # finalized manifest and independent validation status.

    serialization_round_trip_summary.update({ "independent_process_validation_completed": True,
        "dataset_manifest_sha256": dataset_manifest_sha256, "dataset_manifest_bytes": (
            DATASET_MANIFEST_PATH.stat().st_size ), "training_package_mib": (
            final_training_package_bytes / (1024 ** 2) ), "preprocessing_audit_mib": (
            final_audit_artifact_bytes / (1024 ** 2) ), "total_registered_artifact_mib": (
            final_registered_artifact_bytes / (1024 ** 2) ),
        "serialization_checks_passed": int(final_serialization_validation_df['passed_checks'].sum()),
        "serialization_checks_total": int(final_serialization_validation_df['total_checks'].sum()), })

    final_serialization_summary = { **serialization_round_trip_summary, "independent_process_confirmed": (
            independent_process_confirmed ), "independent_process_checks_passed": (
            independent_validation_report["passed_checks"] ), "independent_process_checks_total": (
            independent_validation_report["total_checks"] ), "independent_process_artifacts_verified": (
            independent_validation_report['required_artifacts_verified'] ),
        "independent_process_feature_values_inspected": (
            independent_validation_report['inspected_feature_values'] ),
        "independent_process_nonfinite_feature_values": (
            independent_validation_report['nonfinite_feature_values'] ),
        "final_registered_artifacts_verified": len(final_integrity_verification_df),
        "finalization_checks_passed": int(finalization_validation_df['Passed'].sum()),
        "finalization_checks_total": len(finalization_validation_df),
        "all_serialization_checks_passed": bool(final_serialization_validation_df['all_checks_passed'].all()),
        "feature_fingerprint_unchanged": ( finalized_feature_sha256 == reference_feature_sha256 ),
        "ready_for_model_training": True, "independent_process_seconds": (
            independent_validation_report['execution_seconds'] ), "final_serialization_cell_seconds": (
            perf_counter() - independent_validation_start ), }

    final_serialization_summary_df = pd.DataFrame(final_serialization_summary.items(), columns=['Metric', 'Value'])

    print("\nFINAL SERIALIZATION SUMMARY")

    display(final_serialization_summary_df)

    print("\n" + "=" * 75)
    print("FINAL DATASET SERIALIZATION STATUS")

    print( "\nIndependent process checks passed: " f"{independent_validation_report['passed_checks']}/"
        f"{independent_validation_report['total_checks']}" )

    print( "Finalization checks passed: " f"{finalization_validation_df['Passed'].sum()}/"
        f"{len(finalization_validation_df)}" )

    print( "Total serialization checks passed: " f"{final_serialization_summary['serialization_checks_passed']}/"
        f"{final_serialization_summary['serialization_checks_total']}" )

    print( "Final registered artifact fingerprints verified: "
        f"{final_integrity_verification_df['fingerprint_matches'].sum()}/"
        f"{len(final_integrity_verification_df)}" )

    print('\nFinal dataset manifest:', DATASET_MANIFEST_PATH)

    print('Final manifest SHA-256:', dataset_manifest_sha256)

    print('Feature SHA-256:', finalized_feature_sha256)

    print('Feature fingerprint unchanged:', finalized_feature_sha256 == reference_feature_sha256)

    print(f'Final training package storage: {final_training_package_bytes / 1024 ** 2:.4f} MiB')

    print(f"Independent process execution time: {independent_validation_report['execution_seconds']:.4f} seconds")

    print(f'Final serialization cell execution time: {perf_counter() - independent_validation_start:.4f} seconds')

    print("\nNo original audio files were modified.")
    print("No original feature values were modified.")
    print("No original target values were modified.")
    print("No intermediate preprocessing artifacts were modified.")
    print("No experimental partition assignments were modified.")
    print("No normalization parameters were fitted.")
    print("No predictive models were trained.")

    print('\nOnly the dataset validation summary and manifest were updated to record the final validation status.')

    print('\nDATASET SERIALIZATION COMPLETED SUCCESSFULLY.')

    print('The serialized dataset can be loaded independently of the preprocessing notebook.')
