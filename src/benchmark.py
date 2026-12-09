"""Short disposable timing and synthetic integration tests; no model selection."""
import gc
import tempfile
from pathlib import Path
from time import perf_counter
from math import ceil
import numpy as np
import pandas as pd
import tensorflow as tf
from .models import build_cnn, compile_cnn
from .data_loader import make_tf_dataset
from .normalization import fit_global_zscore
from .config import EXPECTED_PARAMETERS


def available_ram_gib():
    try:
        import psutil
        return psutil.virtual_memory().available / 1024**3
    except ImportError:
        return None


class BatchTimer(tf.keras.callbacks.Callback):
    """Record training and evaluation batch execution times."""

    def __init__(self):
        super().__init__()
        self.train_times = []
        self.evaluation_times = []
        self.batch_start = None

    def on_train_batch_begin(self, batch, logs=None):
        self.batch_start = perf_counter()

    def on_train_batch_end(self, batch, logs=None):
        self.train_times.append(
            perf_counter() - self.batch_start
        )

    def on_test_batch_begin(self, batch, logs=None):
        self.batch_start = perf_counter()

    def on_test_batch_end(self, batch, logs=None):
        self.evaluation_times.append(
            perf_counter() - self.batch_start
        )

def benchmark_cnn(
    architecture,
    batch_size,
    feature_array,
    target_array,
    indices,
    normalization_parameters,
    model_configs,
    training_config,
    benchmark_config,
):
    """Measure computational throughput without selecting a model."""

    tf.keras.backend.clear_session()
    gc.collect()

    model = None
    dataset = None
    timer = None

    try:

        model = build_cnn(
            architecture=architecture,
            input_shape=tuple(training_config["input_shape"]),
            num_classes=training_config["num_classes"],
            model_configs=model_configs,
            seed=benchmark_config["random_seed"],
        )

        compile_cnn(model, training_config)

        dataset = make_tf_dataset(
            feature_array=feature_array,
            target_array=target_array,
            indices=indices,
            normalization_parameters=normalization_parameters,
            batch_size=batch_size,
            shuffle=True,
            seed=benchmark_config["random_seed"],
        )

        timer = BatchTimer()

        warmup_batches = benchmark_config["warmup_batches"]
        measured_batches = benchmark_config["measured_batches"]

        training_steps = warmup_batches + measured_batches

        # A fixed number of full batches is sufficient for timing.
        if len(indices) < training_steps * batch_size:
            raise ValueError("Insufficient benchmark observations.")

        configuration_start = perf_counter()

        # Benchmark training, including data loading and normalization.
        model.fit(
            dataset.take(training_steps),
            epochs=1,
            steps_per_epoch=training_steps,
            callbacks=[timer],
            verbose=0,
        )

        # Time an evaluation workload using benchmark data only.
        evaluation_warmup = 2
        evaluation_measured = 5
        evaluation_steps = evaluation_warmup + evaluation_measured

        model.evaluate(
            dataset.take(evaluation_steps),
            steps=evaluation_steps,
            callbacks=[timer],
            verbose=0,
        )

        training_times = np.asarray(
            timer.train_times[warmup_batches:],
            dtype=np.float64,
        )

        evaluation_times = np.asarray(
            timer.evaluation_times[evaluation_warmup:],
            dtype=np.float64,
        )

        if len(training_times) != measured_batches:
            raise RuntimeError("Incomplete training timing measurements.")

        if len(evaluation_times) != evaluation_measured:
            raise RuntimeError("Incomplete evaluation timing measurements.")

        if (
            not np.isfinite(training_times).all()
            or not np.isfinite(evaluation_times).all()
            or np.any(training_times <= 0)
            or np.any(evaluation_times <= 0)
        ):
            raise RuntimeError("Invalid benchmark timing measurements.")

        train_batch_seconds = float(training_times.mean())
        eval_batch_seconds = float(evaluation_times.mean())

        return {
            "architecture": architecture,
            "batch_size": batch_size,
            "status": "completed",
            "parameters": model.count_params(),
            "train_batch_seconds": train_batch_seconds,
            "train_batch_std_seconds": float(
                training_times.std(ddof=0)
            ),
            "evaluation_batch_seconds": eval_batch_seconds,
            "train_segments_per_second": (
                batch_size / train_batch_seconds
            ),
            "evaluation_segments_per_second": (
                batch_size / eval_batch_seconds
            ),
            "first_training_batch_seconds": float(
                timer.train_times[0]
            ),
            "measured_training_batches": len(training_times),
            "measured_evaluation_batches": len(evaluation_times),
            "available_ram_after_gib": available_ram_gib(),
            "configuration_seconds": (
                perf_counter() - configuration_start
            ),
        }

    except tf.errors.ResourceExhaustedError as error:

        return {
            "architecture": architecture,
            "batch_size": batch_size,
            "status": "resource_exhausted",
            "reason": str(error)[:300],
        }

    finally:

        del model, dataset, timer

        tf.keras.backend.clear_session()
        gc.collect()


def synthetic_integration_check(data, plan, architecture):
    """One synthetic optimizer update and a full model round trip."""
    tf.keras.backend.clear_session()
    gc.collect()
    cfg = plan['training_config']
    batch = plan['batch_sizes'][architecture]
    model = compile_cnn(build_cnn(architecture, data.input_shape, data.num_classes,
                                  plan['model_configs'], cfg['random_seed']), cfg)
    try:
        assert model.count_params() == EXPECTED_PARAMETERS[architecture]
        assert tuple(model.input_shape[1:]) == data.input_shape
        assert tuple(model.output_shape[1:]) == (data.num_classes,)
        rng = np.random.default_rng(cfg['random_seed'])
        x = rng.normal(size=(batch, *data.input_shape)).astype(np.float32)
        y = np.arange(batch, dtype=np.int32) % data.num_classes
        loss = model.train_on_batch(x, y)
        if not np.isfinite(loss).all() or int(model.optimizer.iterations.numpy()) != 1:
            raise RuntimeError('Synthetic optimization failed')
        expected = model(x[:2], training=False).numpy()
        assert expected.shape == (2, data.num_classes)
        assert np.isfinite(expected).all() and (expected >= 0).all()
        np.testing.assert_allclose(expected.sum(1), 1, atol=1e-6)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'synthetic.keras'
            model.save(str(path))
            loaded = tf.keras.models.load_model(str(path), compile=False)
            actual = loaded(x[:2], training=False).numpy()
            np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=1e-5)
            del loaded
        return {'architecture': architecture, 'batch_size': batch,
                'parameters': model.count_params(), 'synthetic_optimizer_steps': 1,
                'serialization_max_abs_difference': float(np.max(np.abs(expected-actual))),
                'status': 'passed'}
    finally:
        del model
        tf.keras.backend.clear_session()
        gc.collect()


def run_benchmark(data, plan):
    """Benchmark only the predefined eligible observations; discard weights/statistics."""
    meta = data.metadata
    if not pd.api.types.is_bool_dtype(meta['benchmark_eligible']):
        raise ValueError('Unexpected benchmark eligibility dtype')
    subset = meta.loc[meta['benchmark_eligible']]
    idx = subset.feature_index.to_numpy(dtype=np.int64)
    if len(idx) != 3150 or subset.recording_id.nunique() != 315 or not np.isin(idx, data.folds[0][2]).all():
        raise ValueError('Unexpected benchmark membership')
    if not np.isin(idx, data.development).all():
        raise ValueError('Benchmark contains reserved test observations')
    if subset.class_id.nunique() != data.num_classes:
        raise ValueError('Benchmark class coverage incomplete')
    options = {'random_seed': plan['training_config']['random_seed'],
               'warmup_batches': 5, 'measured_batches': 20}
    ram = available_ram_gib()
    if ram is not None and ram < 2.5:
        raise RuntimeError(f'Available RAM {ram:.2f} GiB. Release unused kernels before benchmarking.')
    normalization = fit_global_zscore(data.features, idx, batch_size=32, epsilon=data.epsilon)
    results = []
    for architecture, batches in [('baseline', (16, 32)), ('compact', (8, 16, 32))]:
        for batch in batches:
            ram = available_ram_gib()
            # Preventive thresholds are heuristics, not measurements of peak use.
            minimum = 2.5 if architecture == 'baseline' or batch < 32 else 3.0
            if ram is not None and ram < minimum:
                result = {'architecture':architecture, 'batch_size':batch,
                          'status':'skipped_memory', 'available_ram_after_gib':ram}
            else:
                print(f'Benchmarking {architecture}, batch {batch}', flush=True)
                result = benchmark_cnn(architecture, batch, data.features, data.targets, idx,
                                       normalization, plan['model_configs'], plan['training_config'], options)
            results.append(result)
            print(result['status'], flush=True)
    return pd.DataFrame(results)


def estimate_runtime(data, plan, benchmark_results, margin=1.25, overhead_seconds=600):
    """Use actual fold sizes, fixed batches and the worst-case final architecture."""
    rows = []
    for arch in plan['models']:
        batch = plan['batch_sizes'][arch]
        match = benchmark_results.loc[(benchmark_results.architecture == arch) &
                                      (benchmark_results.batch_size == batch) &
                                      (benchmark_results.status == 'completed')]
        if len(match) != 1:
            continue
        r = match.iloc[0]
        train, val = r.train_batch_seconds, r.evaluation_batch_seconds
        cv = margin * sum(ceil(len(tr)/batch)*train + ceil(len(va)/batch)*val for _,_,tr,va in data.folds)
        final = margin * ceil(len(data.development)/batch)*train
        rows.append({'architecture':arch,'batch_size':batch,'mean_cv_epoch_seconds':cv/5,
                     'cv_hours_at_cap':cv*plan['max_epochs']/3600,
                     'final_hours_at_cap':final*plan['max_epochs']/3600})
    frame = pd.DataFrame(rows)
    total = None if len(frame) != len(plan['models']) else float(frame.cv_hours_at_cap.sum()+frame.final_hours_at_cap.max()+overhead_seconds/3600)
    return frame, total
