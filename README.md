# Music Genre Classification with Convolutional Neural Networks

**Savearth — AI Python Code Challenge | Bruno Oliveira | December 2026**

A Python pipeline for automatic classification of music genres from WAV audio. It combines audio quality control, Log-Mel spectrogram extraction, convolutional neural networks (CNNs), grouped cross-validation, independent evaluation and file-based inference.

The selected Compact CNN achieved **82.01% recording-level accuracy and 82.16% macro F1-score** on 139 reserved test recordings. The trained model is provided as a portable Keras bundle; retraining is not required for prediction.

## 1. Quick start — classify a WAV file

Python 3.11 is recommended (development environment: Python 3.11.18, TensorFlow 2.15.1, Keras 2.15.0). Run the commands from the repository root. The following example uses Windows Anaconda Prompt; equivalent virtual environments can be used.

```cmd
conda create -n music-genre python=3.11 -y
conda activate music-genre
python -m pip install -r requirements.txt
python predict.py "path\to\audio.wav"
```

Replace the example path with an accessible WAV file. No training data or experiment directories are needed for prediction. Keep the complete `artifacts/final_model/` bundle intact.

Additional options:

```cmd
python predict.py "path\to\audio.wav" --segments --repeat 5
python predict.py "path\to\audio.wav" --json
python predict.py --help
```

The output includes the predicted genre, class probabilities, analyzed duration and inference timings. `--segments` displays individual segment predictions; `--json` returns structured results; `--repeat` benchmarks repeated predictions with the model already loaded.

**Supported classes:** blues, classical, country, disco, hiphop, jazz, metal, pop, reggae and rock.

Example from the supplied audio collection:

```text
Predicted genre: blues
Top softmax probability: 0.9762 (not calibrated confidence)
Audio analyzed: 30.000 s; segments: 10
```

This is a functional example, not an additional generalization result. The classifier is closed-set: an out-of-distribution recording can still be assigned one of the ten supported genres.

## 2. Pipeline and experimental design

```text
WAV audio → quality control and acoustic grouping → grouped partitions
          → mono / 22,050 Hz / duration standardization
          → 3-second segments → Log-Mel spectrograms
          → training-fitted global Z-score normalization → CNN
          → mean segment probabilities → recording-level genre
```

### Dataset preparation

The supplied collection contains 1,000 WAV recordings across ten genres. After excluding one unreadable recording, 34 redundant recordings and two recordings with conflicting genre labels in the detected duplicate analysis, 963 recordings (958 acoustic groups) remain.

| Configuration | Value |
|---|---|
| Sampling rate | 22,050 Hz, mono |
| Standard recording duration | 30 s; end truncation or zero-padding |
| Segment duration / overlap | 3 s / 0% |
| FFT and window length | 2,048 samples, Hann window |
| Hop length | 512 samples |
| Mel bands / frequency range | 128 / 0–11,025 Hz |
| Log-Mel input | 128 × 130 × 1, float32 |
| Normalization | Global Z-score, fitted on training data only |
| Retained segments | 9,630 |

Log-Mel spectrograms provide a compact time-frequency representation suited to convolutional feature extraction. No waveform amplitude normalization, data augmentation or class weighting was applied in the reported experiments.

### Evaluation protocol

Protocol B reserves 139 recordings (1,390 segments) for independent testing. The remaining 824 recordings (8,240 segments) are divided into five stratified grouped development folds. Recording segments and identified acoustic groups remain together; class proportions are approximately preserved.

Two CNNs are compared on identical development partitions:

| Architecture | Convolutional blocks | Filters | Parameters |
|---|---|---|---:|
| Lightweight CNN (`baseline`) | 3, one convolution per block | 16, 32, 64 | 28,442 |
| Compact CNN (`compact`) | 4, two convolutions per block | 16, 32, 64, 128 | 312,474 |

Both use batch normalization, ReLU, max pooling, dropout, global average pooling and a Softmax classifier. Training uses Adam (initial learning rate 0.001), sparse categorical cross-entropy, batch size 32, a maximum of 50 epochs, early stopping (patience 10) and learning-rate reduction (patience 4, factor 0.5). The base random seed is 42.

The best checkpoint of each fold is selected by minimum validation loss. The winning architecture is selected by mean recording-level macro F1 across the five folds. The Compact CNN was selected and refitted for 21 epochs on the full development set, using the median best epoch and development-derived learning-rate schedule. The reserved test set was not used for optimization or model selection.

At recording level, class probabilities are averaged over the corresponding segments before taking the class with the highest mean probability.

## 3. Results

### Development cross-validation (recording level)

Values are mean ± sample standard deviation across five folds; variability is descriptive, not a confidence interval.

| Architecture | Accuracy | Macro F1 | Macro ROC-AUC (OvR) |
|---|---:|---:|---:|
| Baseline CNN | 79.98% ± 2.59% | 79.63% ± 2.63% | 97.63% ± 0.37% |
| **Compact CNN** | **84.22% ± 1.91%** | **84.23% ± 1.94%** | **98.30% ± 0.36%** |

The Compact CNN improved mean recording-level macro F1 by 4.60 percentage points and outperformed the Baseline on this metric in all five folds.

### Independent test — final Compact CNN

| Metric | Segment level | Recording level |
|---|---:|---:|
| Cross-entropy loss | 0.9512 | 0.5381 |
| Accuracy | 76.98% | **82.01%** |
| Macro precision | 80.43% | 87.12% |
| Macro recall | 76.86% | 81.88% |
| Macro F1 | 76.78% | **82.16%** |
| Macro specificity | 97.44% | 98.00% |
| Macro ROC-AUC (OvR) | 97.37% | 98.85% |

114 of 139 test recordings were classified correctly. Recording-level metrics are primary because segments from the same recording are dependent. ROC-AUC measures class-specific ranking across thresholds and does not imply 98.85% classification accuracy or calibrated probabilities. A final audit recomputed the aggregate metrics from the original saved test probabilities and confirmed their correspondence to the reserved test labels.

The Compact CNN exhibited overfitting in development learning curves, partly mitigated by early stopping and checkpoint selection. Its independent macro F1 was 2.07 percentage points below its mean development macro F1. Frequent errors included Country → Rock and Jazz → Classical. See [the evaluation notebook](04_Model_Evaluation.ipynb) for learning curves, class-specific metrics, confusion matrices, ROC curves and discussion.

### Computational performance

Measured on a Windows laptop with an AMD Ryzen 7 5800H, 16 GB RAM and CPU-only TensorFlow.

| Measurement | Observed value |
|---|---:|
| Baseline CV training (5 completed folds) | 1 h 16 min 26 s |
| Compact CV training (5 completed folds) | 2 h 02 min 55 s |
| Final refit (21 epochs) | 21 min 34 s |
| Total completed training time | approx. 3 h 41 min |
| Published Keras model | 3.70 MiB |
| Model setup, including imports | 18.255 s |
| First WAV prediction after setup | 3.309 s |
| Warm WAV prediction, median of 4 repeats | 0.162 s |

Training times exclude preparation, preliminary tests, inactivity and an interrupted attempt. The WAV benchmark used one 30-second example from the supplied collection; model setup and lazy initialization are distinguished from repeated inference. A reference consistency check reproduced stored test probabilities for one previously evaluated recording with a maximum absolute difference of 2.03 × 10⁻⁶.

These measurements support fast file-based inference with an initialized model on the tested hardware. Continuous microphone/streaming classification and latency on external collections were not benchmarked.

## 4. Repository organization

```text
.
├── README.md
├── requirements.txt
├── 01_EDA.ipynb
├── 02_Data_Preprocessing.ipynb
├── 03_Model_Training.ipynb
├── 04_Model_Evaluation.ipynb
├── 05_Short_Report.ipynb
├── prepare_data.py
├── train.py
├── evaluate.py
├── predict.py
├── smoke_test.py
├── export_model.py
├── verify_inference.py
├── configs/
│   └── protocol_b_50.json
├── src/                     # Shared preprocessing, training, evaluation and inference
└── artifacts/
    └── final_model/          # Trained model and associated metadata
```

The first four notebooks document exploratory analysis, data preparation, architecture benchmarking and evaluation, respectively. The fifth notebook is a self-contained [scientific report](05_Short_Report.ipynb), with saved tables, figures, mathematical explanations and discussion. Full predictive training is performed by `train.py`; the training notebook documents computational feasibility checks and benchmarks, not the definitive cross-validation experiment. The evaluation notebook and `evaluate.py` share the evaluation implementation. Saved notebook outputs can be read without rerunning training.

## 5. Reproduce the full experiment (optional)

Prediction does not require this section. Full reproduction requires the original supplied WAV collection, placed locally as `Data/genres_original/<genre>/<file>.wav`. The original supplied CSV files are also needed to reproduce the corresponding EDA sections. Raw data and generated datasets are intentionally excluded from version control.

Use the environment installed in Section 1. Allow several GiB for numerical datasets, backups and experiment outputs. Do not run preprocessing and training concurrently.

### 5.1 Prepare and validate the dataset

```cmd
python -u prepare_data.py --rebuild
python prepare_data.py --check-only
```

The standalone preparation pipeline performs audio auditing, duplicate detection, acoustic grouping, partitioning, feature extraction and serialization. It writes the validated package to `Data/processed/`. When a previous package exists, the rebuild retains it as a timestamped backup and checks equivalence before accepting the replacement. Inspect any failure or rollback message before proceeding. The historical preprocessing notebook passed 234 mandatory checks; the standalone rebuild passed 227 after restricting the file-integrity audit to the intended historical artifacts. All eight reconstruction comparisons passed. For a fresh reproduction, use a separate project copy or preserve the original matching dataset and experiment directory: a new manifest fingerprint will prevent resuming a previously frozen experiment even when the features and partitions are unchanged.

### 5.2 Verify integration and train

```cmd
python train.py --config configs/protocol_b_50.json --check-only
python -u smoke_test.py
python -u train.py --config configs/protocol_b_50.json --hours 9.5 --final-reserve-minutes 90
```

The smoke test runs one disposable development epoch per architecture. Its models are not reused in the definitive experiment. Training creates a timestamped experiment under `artifacts/models/`; the hours and final reserve are computational budgets, not fixed training durations. Allow additional time on slower hardware.

For every completed fold, the script saves epoch histories (training/validation loss and accuracy, learning rate), the best checkpoint, normalization parameters, validation predictions and metrics. The final refit has training metrics only because it uses all development data. Keras may include empty validation columns in its CSV; they do not represent validation results. If a run is interrupted, verified completed folds can be reused; incomplete folds restart in separate attempt directories.

For the remaining commands, set `RUN_DIR` in Windows CMD/Anaconda Prompt to the actual timestamped directory printed by the training script (the value below is an example placeholder):

```cmd
set "RUN_DIR=artifacts\models\protocol_B_REPLACE_WITH_ACTUAL_TIMESTAMP"
```

Resume an incomplete run, if necessary, without changing its frozen experimental configuration:

```cmd
python -u train.py --run-dir "%RUN_DIR%" --hours 9.5 --final-reserve-minutes 90
```

### 5.3 Evaluate and export

Once both architectures and the final refit have completed:

```cmd
python -u evaluate.py --run-dir "%RUN_DIR%"
python export_model.py --run-dir "%RUN_DIR%" --output artifacts/reproduced_model
python verify_inference.py --run-dir "%RUN_DIR%" --model-dir artifacts/reproduced_model
python predict.py "path\to\audio.wav" --model-dir artifacts/reproduced_model
```

The evaluation verifies model and dataset provenance before predicting the independent test set. It produces metrics, probability tables and figures in the run's `evaluation/` directory. Verified existing evaluation results are reused. The alternative export destination protects the original delivered model; the exporter refuses to overwrite an existing destination.

For notebook-based evaluation of a reproduced run, set `RUN_NAME` in `04_Model_Evaluation.ipynb` to that run's directory name. Saved notebook outputs describe the original experiments. Numerical reproducibility may depend on library versions, hardware and floating-point operation ordering; strict bitwise determinism is not claimed.

## 6. Published model bundle

The delivered `artifacts/final_model/` contains the following files:

| File | Purpose |
|---|---|
| `best_model.keras` | Selected Compact CNN, refitted on all development recordings |
| `normalization_params.json` | Development-fitted feature normalization |
| `preprocessing_config.json` | Audio and Log-Mel settings |
| `class_mapping.json` | Output class order |
| `model_metadata.json` | Training metadata and artifact fingerprints |
| `model_selection.json` | Frozen architecture-selection decision |
| `training_config.json` | Experimental configuration |
| `training_history.csv` | Final refit history |
| `learning_curves.png` | Original final training loss and accuracy plot (historical legend includes an empty validation entry; no validation values were recorded) |
| `publication.json` | Export provenance and independent test metrics |

The `.keras` file is the original evaluated model, not an intermediate cross-validation checkpoint. SHA-256 verification was performed during export. Raw data, processed arrays, full training attempts, local benchmark outputs and diagnostic images are retained locally rather than committed to Git. The original model bundle is preserved byte-for-byte; the evaluation notebook displays the final refit with training-only curves.

## 7. Limitations and future work

- Acoustic grouping reduces duplicate-related leakage, but artist/album independence cannot be guaranteed. Exploratory analysis and curation preceded final partitioning.
- The independent test contains 139 recordings; external collection performance and probability calibration remain unverified.
- Longer WAV inputs are truncated to the first 30 seconds. Shorter inputs use zero-padding of the last partial segment and exclude fully padded segments from aggregation. Performance on arbitrary durations has not been independently established.
- Future work could investigate augmentation, stronger regularization, multiple seeds, artist-aware splits, calibration and external evaluation, using an untouched test set for any new final comparison.
- The pinned direct dependencies resolved successfully in a Windows Python 3.11 pip dry-run. The complete pipeline was executed in the development environment; an actual fresh-environment installation and cross-platform execution have not been independently tested.

For a consolidated scientific discussion, mathematical
background, experimental results and methodological
limitations, see the [Scientific Report](05_Short_Report.ipynb).

---

Developed by Bruno Oliveira for the Savearth AI Python Code Challenge. Detailed methodology, validation checks and experimental outputs are documented in the accompanying notebooks.

