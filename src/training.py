"""Independent fold fitting and final refitting using frozen settings."""
import gc
import hashlib
from time import perf_counter
import numpy as np
import pandas as pd
import tensorflow as tf
from .data_loader import make_tf_dataset, load_json
from .models import build_cnn, compile_cnn
from .normalization import fit_experimental_normalization, fit_global_zscore, apply_global_zscore
from .metrics import prediction_tables
from .history import save_learning_curves
from .model_io import save_json, make_attempt, verified_fold
from .integrity import file_sha256

class Deadline(tf.keras.callbacks.Callback):
    def __init__(self, deadline):
        super().__init__(); self.deadline = deadline; self.hit = False
    def on_epoch_end(self, epoch, logs=None):
        if perf_counter() >= self.deadline:
            self.hit = True
            self.model.stop_training = True
            print('Training time boundary reached.', flush=True)

class LearningRateHistory(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.lr_used = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs['lr_used'] = self.lr_used


def history_table(path, validation=True):
    h = pd.read_csv(path)
    cols = ['loss', 'accuracy', 'lr_used'] + (['val_loss', 'val_accuracy'] if validation else [])
    if h.empty or not np.isfinite(h[cols].to_numpy(dtype=float)).all():
        raise RuntimeError('Incomplete or nonfinite training history.')
    h['epoch_number'] = h.epoch.astype(int) + 1
    if not np.array_equal(h.epoch_number, np.arange(1, len(h)+1)):
        raise RuntimeError('Nonconsecutive training epochs')
    return h


def fold_callbacks(attempt, deadline, cfg):
    timer = Deadline(deadline)
    early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min',
        patience=cfg['early_stopping_patience'], min_delta=cfg['early_stopping_min_delta'], restore_best_weights=False, verbose=1)
    callbacks = [tf.keras.callbacks.TerminateOnNaN(), LearningRateHistory(),
        tf.keras.callbacks.ModelCheckpoint(str(attempt/'best_model.keras'), monitor='val_loss', mode='min', save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', mode='min', factor=cfg['reduce_lr_factor'],
            patience=cfg['reduce_lr_patience'], min_lr=cfg['minimum_learning_rate'], min_delta=1e-4, verbose=1),
        early, tf.keras.callbacks.CSVLogger(str(attempt/'training_history.csv')), timer]
    return callbacks, timer, early


def new_model(data, plan, architecture, seed):
    return compile_cnn(build_cnn(architecture, data.input_shape, data.num_classes, plan['model_configs'], seed), plan['training_config'])


def train_fold(data, plan, run_dir, architecture, fold, deadline):
    i, column, tr, va = fold
    parent = run_dir/architecture/f'fold_{i}'
    existing = verified_fold(parent)
    if existing is not None:
        if existing['architecture'] != architecture or existing['fold'] != i:
            raise ValueError('Completed fold identity mismatch')
        print(f'Reusing verified {architecture}, fold {i}', flush=True)
        return existing
    attempt = make_attempt(parent)
    start = perf_counter()
    model = best = train_ds = val_ds = callbacks = timer = early = None
    tf.keras.backend.clear_session(); gc.collect()
    try:
        cfg = plan['training_config']
        params = fit_experimental_normalization(data.features, data.metadata, column, batch_size=32, epsilon=data.epsilon)
        if params['fit_partition'] != 'train' or params['n_features'] != len(tr):
            raise ValueError('Incorrect normalization scope')
        save_json(params, attempt/'normalization_params.json')
        batch, seed = plan['batch_sizes'][architecture], cfg['random_seed'] + i - 1
        train_ds = make_tf_dataset(data.features, data.targets, tr, params, batch, shuffle=True, seed=seed)
        val_ds = make_tf_dataset(data.features, data.targets, va, params, batch, shuffle=False, seed=seed)
        model = new_model(data, plan, architecture, seed)
        callbacks, timer, early = fold_callbacks(attempt, deadline, cfg)
        save_json({'architecture':architecture,'fold':i,'partition_column':column,'seed':seed,'batch_size':batch,
                   'max_epochs':plan['max_epochs'],'train_segments':len(tr),'validation_segments':len(va)}, attempt/'run_config.json')
        print(f'\n{architecture} | fold {i}/5 | batch {batch} | cap {plan["max_epochs"]}', flush=True)
        model.fit(train_ds, validation_data=val_ds, epochs=plan['max_epochs'], callbacks=callbacks, verbose=2)
        h = history_table(attempt/'training_history.csv')
        save_learning_curves(attempt/'training_history.csv', attempt/'learning_curves.png', f'{architecture} — fold {i}')
        if len(h) < plan['max_epochs'] and not early.stopped_epoch:
            status = 'time_limit' if timer.hit else 'unexpected_early_termination'
            save_json({'status':status,'seconds':perf_counter()-start}, attempt/'status.json')
            return None
        best_row = h.loc[h.val_loss.idxmin()]
        best = tf.keras.models.load_model(attempt/'best_model.keras', compile=False)
        probabilities = best.predict(val_ds, verbose=0)
        segments, recordings, scores = prediction_tables(data.metadata, data.targets, va, probabilities, data.num_classes)
        segments.to_csv(attempt/'validation_segments.csv', index=False)
        recordings.to_csv(attempt/'validation_recordings.csv', index=False)
        summary = {'architecture':architecture,'fold':i,'attempt':attempt.name,'status':'completed',
                   'epochs_completed':int(len(h)),'best_epoch':int(best_row.epoch_number),'best_val_loss':float(best_row.val_loss),
                   'parameters':int(best.count_params()),'training_seconds':float(perf_counter()-start),**scores}
        filenames = ['best_model.keras','normalization_params.json','training_history.csv','validation_segments.csv','validation_recordings.csv','run_config.json','learning_curves.png']
        summary['fingerprints'] = {name:file_sha256(attempt/name) for name in filenames}
        save_json(summary,parent/'completed.json')
        print(f'Completed {architecture} fold {i}: recording macro F1={scores["recording_macro_f1"]:.4f}', flush=True)
        return summary
    except BaseException as error:
        save_json({'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                   'error':f'{type(error).__name__}: {error}'},attempt/'status.json')
        raise
    finally:
        del model, best, train_ds, val_ds, callbacks, timer, early
        tf.keras.backend.clear_session(); gc.collect()


def refit(data, plan, selection, run_dir, deadline):
    """Use all development data, with an epoch/LR schedule fixed by CV."""
    final_dir = run_dir/'final_model'
    final_dir.mkdir(exist_ok=True)
    marker = final_dir/'model_metadata.json'
    if marker.is_file():
        meta = load_json(marker)
        if meta['status'] != 'trained' or load_json(final_dir/'model_selection.json') != selection:
            raise ValueError('Existing final model does not match the completed selection')
        for name, digest in meta['fingerprints'].items():
            if file_sha256(final_dir/name) != digest:
                raise ValueError(f'Final artifact integrity failure: {name}')
        return meta
    if perf_counter() >= deadline:
        raise RuntimeError('No remaining time for final fitting')
    # Keep incomplete final attempts separate; publish only a verified complete bundle.
    attempt = make_attempt(final_dir)
    start = perf_counter()
    arch = selection['selected_architecture']; epochs = selection['final_epochs']
    seed = plan['training_config']['random_seed']
    tf.keras.backend.clear_session(); gc.collect()
    params = fit_global_zscore(data.features,data.development,batch_size=32,epsilon=data.epsilon)
    dev_meta = data.metadata.iloc[data.development]
    params.update({'fit_partition':'development','partition_column':'protocol_b_partition',
                   'n_recordings':int(dev_meta.recording_id.nunique()),'n_acoustic_groups':int(dev_meta.acoustic_group_id.nunique()),
                   'training_indices_sha256':hashlib.sha256(np.sort(data.development).astype('<i8').tobytes()).hexdigest()})
    assert params['n_features'] == len(data.development)
    for name,value in [('normalization_params.json',params),('preprocessing_config.json',data.preprocessing),
                       ('class_mapping.json',data.class_mapping),('training_config.json',plan),('model_selection.json',selection)]:
        save_json(value,attempt/name)
    ds = make_tf_dataset(data.features,data.targets,data.development,params,selection['batch_size'],shuffle=True,seed=seed)
    model = new_model(data,plan,arch,seed)
    timer = Deadline(deadline)
    path = attempt/'best_model.keras'
    model.fit(ds,epochs=epochs,verbose=2,callbacks=[tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.LearningRateScheduler(lambda e,lr: selection['final_learning_rates'][e]),LearningRateHistory(),
        tf.keras.callbacks.ModelCheckpoint(str(path),save_best_only=False),tf.keras.callbacks.CSVLogger(str(attempt/'training_history.csv')),timer])
    h = history_table(attempt/'training_history.csv',validation=False)
    save_learning_curves(attempt/'training_history.csv', attempt/'learning_curves.png', f'{arch} — final development refit')
    if len(h) != epochs:
        save_json({'status':'time_limited' if timer.hit else 'incomplete','completed_epochs':len(h)},attempt/'status.json')
        raise RuntimeError(f'Final fitting incomplete; checkpoint retained in {attempt}. Resume to repeat final fitting.')
    sample = apply_global_zscore(data.features[data.development[:8]],params)
    before = model(sample,training=False).numpy()
    reloaded = tf.keras.models.load_model(path,compile=False)
    after = reloaded(sample,training=False).numpy()
    if not np.isfinite(after).all() or not np.allclose(after.sum(1),1,atol=1e-5):
        raise ValueError('Invalid reloaded model predictions')
    np.testing.assert_allclose(before,after,rtol=1e-5,atol=1e-6)
    if file_sha256(data.manifest_path) != data.manifest_hash:
        raise ValueError('Dataset manifest changed during training')
    files = ['best_model.keras','normalization_params.json','preprocessing_config.json','class_mapping.json','training_config.json','model_selection.json','training_history.csv','learning_curves.png']
    import shutil
    for name in files:
        shutil.copy2(attempt/name,final_dir/name)
    meta = {'status':'trained','architecture':arch,'protocol':'B','input_shape':list(data.input_shape),
            'num_classes':data.num_classes,'parameters':int(reloaded.count_params()),'training_segments':len(data.development),
            'training_recordings':int(dev_meta.recording_id.nunique()),'planned_epochs':epochs,'completed_epochs':len(h),
            'training_seconds':perf_counter()-start,'independent_test_evaluated':False,'attempt':attempt.name,
            'serialization_max_absolute_difference':float(np.max(np.abs(before-after))),
            'fingerprints':{name:file_sha256(final_dir/name) for name in files}}
    save_json(meta,marker)
    del model,reloaded,ds
    tf.keras.backend.clear_session(); gc.collect()
    return meta
