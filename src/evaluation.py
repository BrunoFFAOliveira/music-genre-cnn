"""Read frozen development results and evaluate a published Protocol B model.

No model fitting, normalization fitting, checkpoint selection or test-driven tuning.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import shutil
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve, roc_auc_score
from .config import load_plan, EXPECTED_PARAMETERS
from .data_loader import load_json, load_training_data, make_tf_dataset
from .integrity import file_sha256
from .model_io import verified_fold, save_json, utc_stamp
from .metrics import classification_metrics, prediction_tables

METRICS = ['loss', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_specificity', 'macro_roc_auc_ovr']
SCORE_COLUMNS = [f'{level}_{m}' for level in ('segment','recording') for m in METRICS]
FINAL_FILES = {'best_model.keras','normalization_params.json','preprocessing_config.json','class_mapping.json','training_config.json','model_selection.json','training_history.csv','learning_curves.png'}
FOLD_FILES = {'best_model.keras','normalization_params.json','training_history.csv','validation_segments.csv','validation_recordings.csv','run_config.json','learning_curves.png'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_history(path, validation=True):
    h = pd.read_csv(path)
    columns = ['epoch','loss','accuracy','lr_used'] + (['val_loss','val_accuracy'] if validation else [])
    require(not h.empty and set(columns).issubset(h.columns), f'Invalid history: {path}')
    require(np.isfinite(h[columns].to_numpy(dtype=float)).all(), f'Nonfinite history: {path}')
    require(np.array_equal(h.epoch, np.arange(len(h))), f'Invalid epoch sequence: {path}')
    if not validation:
        # CSVLogger may include validation fields containing only missing values
        # even when fit() has no validation dataset. Never modify the saved CSV.
        validation_columns = [name for name in h.columns if name.startswith('val_')]
        for name in validation_columns:
            require(h[name].isna().all(), f'Unexpected recorded validation values in final refit: {name} ({path})')
        h = h.drop(columns=validation_columns)
    h['epoch_number'] = h.epoch + 1
    return h


def check_normalization(params, indices, partition, column, epsilon):
    expected = hashlib.sha256(np.sort(indices).astype('<i8').tobytes()).hexdigest()
    require(params['fit_partition'] == partition and params['partition_column'] == column
            and params['n_features'] == len(indices) and params['training_indices_sha256'] == expected,
            'Normalization provenance does not match the permitted fitting partition')
    require(np.isfinite(params['mean']) and np.isfinite(params['std']) and params['std'] > 0
            and params['epsilon'] == epsilon, 'Invalid stored normalization statistics')


@dataclass
class EvaluationContext:
    data: object
    run_dir: Path
    plan: dict
    fold_metrics: pd.DataFrame
    comparison: pd.DataFrame
    histories: dict
    oof: dict
    selection: dict
    final_metadata: dict
    final_history: pd.DataFrame
    normalization: dict
    identity: dict


def load_context(project, run_dir):
    """Validate complete development and final artifacts before any test prediction."""
    project = Path(project).resolve()
    run = Path(run_dir)
    run = (project / run).resolve() if not run.is_absolute() else run.resolve()
    require(run.is_relative_to(project/'artifacts/models'), 'Select an experiment within artifacts/models')
    plan = load_plan(run/'experiment_config.json')
    final = run/'final_model'
    if not (final/'model_metadata.json').is_file():
        raise RuntimeError('No published final model. Finish/resume the existing training experiment before evaluation.')
    data = load_training_data(project)
    require(plan['dataset_manifest_sha256'] == data.manifest_hash and plan['dataset_version'] == data.manifest['dataset_version'], 'Experiment and dataset do not match')
    require(tuple(plan['training_config']['input_shape']) == data.input_shape and plan['training_config']['num_classes'] == data.num_classes, 'Input/class configuration mismatch')
    prob_cols = [f'prob_{i}' for i in range(data.num_classes)]
    histories, oof, rows, marker_hashes = {}, {}, [], {}
    for arch in plan['models']:
        segment_parts = []
        for fold, column, tr, va in data.folds:
            parent = run/arch/f'fold_{fold}'
            record = verified_fold(parent)
            require(record is not None, f'Missing completed fold: {arch}/{fold}')
            require(record['status']=='completed' and record['architecture']==arch and record['fold']==fold
                    and record['parameters']==EXPECTED_PARAMETERS[arch] and FOLD_FILES.issubset(record['fingerprints']), f'Invalid fold identity: {arch}/{fold}')
            attempt = parent/record['attempt']
            cfg = load_json(attempt/'run_config.json')
            require(cfg['architecture']==arch and cfg['fold']==fold and cfg['partition_column']==column
                    and cfg['batch_size']==plan['batch_sizes'][arch] and cfg['max_epochs']==plan['max_epochs']
                    and cfg['train_segments']==len(tr) and cfg['validation_segments']==len(va)
                    and cfg['seed']==plan['training_config']['random_seed']+fold-1, 'Fold configuration mismatch')
            check_normalization(load_json(attempt/'normalization_params.json'), tr, 'train', column, data.epsilon)
            history = read_history(attempt/'training_history.csv')
            require(len(history)==record['epochs_completed'] and len(history)<=plan['max_epochs']
                    and int(history.loc[history.val_loss.idxmin(),'epoch_number'])==record['best_epoch']
                    and np.isclose(history.val_loss.min(),record['best_val_loss'],rtol=1e-7,atol=1e-8), 'Checkpoint/history mismatch')
            histories[(arch,fold)] = history
            saved = pd.read_csv(attempt/'validation_segments.csv', dtype={p:np.float32 for p in prob_cols}, float_precision='round_trip')
            require(np.array_equal(saved.feature_index.to_numpy(), va), 'Validation prediction indices mismatch')
            segments, recordings, scores = prediction_tables(data.metadata,data.targets,va,saved[prob_cols].to_numpy(),data.num_classes)
            require(saved[['feature_index','recording_id','class_id']].equals(segments[['feature_index','recording_id','class_id']]), 'Validation identities mismatch')
            rec_saved = pd.read_csv(attempt/'validation_recordings.csv', float_precision='round_trip')
            require(rec_saved[['recording_id','class_id']].equals(recordings[['recording_id','class_id']]), 'Recording aggregation identity mismatch')
            np.testing.assert_allclose(rec_saved[prob_cols], recordings[prob_cols], rtol=2e-6, atol=1e-7)
            # Classification loss from saved probabilities is not necessarily identical to Keras val_loss.
            for k,v in scores.items():
                require(np.isclose(v,record[k],rtol=2e-4,atol=1e-6), f'Saved prediction metric mismatch: {arch}/{fold}/{k}')
            rows.append({k:v for k,v in record.items() if k!='fingerprints'})
            marker_hashes[f'{arch}/fold_{fold}/completed.json']=file_sha256(parent/'completed.json')
            segment_parts.append(segments.assign(fold=fold))
        pooled = pd.concat(segment_parts,ignore_index=True).sort_values('feature_index').reset_index(drop=True)
        idx = pooled.feature_index.to_numpy(dtype=np.int64)
        require(np.array_equal(idx,np.sort(data.development)), 'OOF predictions do not cover development exactly once')
        segments, recordings, scores = prediction_tables(data.metadata,data.targets,idx,pooled[prob_cols].to_numpy(),data.num_classes)
        oof[arch] = (segments, recordings, scores)
    frame = pd.DataFrame(rows)
    comparison = frame.groupby('architecture')[SCORE_COLUMNS].agg(['mean','std'])
    comparison.columns = [f'{m}_{s}' for m,s in comparison.columns]
    comparison = comparison.reset_index()
    comparison['parameters'] = comparison.architecture.map(frame.groupby('architecture').parameters.first())
    comparison = comparison.sort_values(['recording_macro_f1_mean','recording_accuracy_mean','parameters','architecture'],ascending=[False,False,True,True]).reset_index(drop=True)
    selection = load_json(run/'model_selection.json')
    arch = comparison.iloc[0].architecture
    selected = frame[frame.architecture.eq(arch)]
    epochs = int(np.median(selected.best_epoch))
    lr_histories = [histories[(arch,i)].lr_used.to_numpy() for i in range(1,6)]
    schedule = [float(np.median([h[min(e,len(h)-1)] for h in lr_histories])) for e in range(epochs)]
    require(selection['selected_architecture']==arch and selection['selection_metric']=='mean_recording_macro_f1'
            and set(selection['eligible_architectures'])==set(plan['models']) and not selection['excluded_incomplete_architectures']
            and not selection['independent_test_evaluated'] and selection['final_epochs']==epochs
            and selection['batch_size']==plan['batch_sizes'][arch]
            and selection['best_fold_epochs']==selected.best_epoch.tolist(), 'Frozen selection does not match development results')
    np.testing.assert_allclose(selection['final_learning_rates'],schedule,rtol=1e-9,atol=1e-12)
    meta = load_json(final/'model_metadata.json')
    require(meta['status']=='trained' and meta['architecture']==arch and meta['protocol']=='B'
            and meta['completed_epochs']==meta['planned_epochs']==epochs
            and meta['training_segments']==len(data.development)
            and meta['training_recordings']==data.metadata.iloc[data.development].recording_id.nunique()
            and meta['parameters']==EXPECTED_PARAMETERS[arch] and meta['num_classes']==data.num_classes
            and tuple(meta['input_shape'])==data.input_shape and not meta['independent_test_evaluated'], 'Final model metadata mismatch')
    require(FINAL_FILES.issubset(meta['fingerprints']), 'Incomplete final bundle fingerprints')
    for name in FINAL_FILES:
        require(file_sha256(final/name)==meta['fingerprints'][name], f'Final bundle integrity failure: {name}')
    require(load_json(final/'model_selection.json')==selection and load_json(final/'training_config.json')==plan
            and load_json(final/'preprocessing_config.json')==data.preprocessing and load_json(final/'class_mapping.json')==data.class_mapping,
            'Published bundle configuration mismatch')
    params = load_json(final/'normalization_params.json')
    check_normalization(params,data.development,'development','protocol_b_partition',data.epsilon)
    final_history = read_history(final/'training_history.csv',validation=False)
    require(len(final_history)==epochs, f'Final refit epoch count mismatch: expected {epochs}, found {len(final_history)}')
    np.testing.assert_allclose(final_history.lr_used,schedule,rtol=1e-6,atol=1e-10)
    identity = {'schema_version':'1.0','dataset_manifest_sha256':data.manifest_hash,
                'experiment_config_sha256':file_sha256(run/'experiment_config.json'),
                'model_selection_sha256':file_sha256(run/'model_selection.json'),
                'model_metadata_sha256':file_sha256(final/'model_metadata.json'),
                'final_model_sha256':meta['fingerprints']['best_model.keras'],'fold_marker_sha256':marker_hashes}
    print(f'Verified 10 completed folds and final {arch} model ({epochs} epochs).',flush=True)
    return EvaluationContext(data,run,plan,frame,comparison,histories,oof,selection,meta,final_history,params,identity)


def per_class_metrics(table, classes):
    labels=np.arange(len(classes)); y=table.class_id.to_numpy(); prob=table[[f'prob_{i}' for i in labels]].to_numpy()
    pred=prob.argmax(axis=1)
    cm=confusion_matrix(y,pred,labels=labels)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    tp=np.diag(cm); fp=cm.sum(axis=0)-tp; fn=cm.sum(axis=1)-tp; tn=cm.sum()-tp-fp-fn
    return pd.DataFrame({'class_id':labels,'genre':classes,'precision':precision,'recall':recall,'f1':f1,'specificity':tn/(tn+fp),
                         'roc_auc_ovr':[roc_auc_score(y==i,prob[:,i]) for i in labels],'support':support})


def annotated_predictions(table, classes):
    table=table.copy()
    probabilities=table[[f'prob_{i}' for i in range(len(classes))]].to_numpy()
    table['predicted_class_id']=probabilities.argmax(1)
    table['true_genre']=np.asarray(classes)[table.class_id.to_numpy()]
    table['predicted_genre']=np.asarray(classes)[table.predicted_class_id.to_numpy()]
    table['max_probability']=probabilities.max(1)
    table['correct']=table.class_id.eq(table.predicted_class_id)
    return table


def confusion_figure(table, classes, title):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    cm=confusion_matrix(table.class_id,table[[f'prob_{i}' for i in range(len(classes))]].to_numpy().argmax(1),labels=np.arange(len(classes)))
    fig=Figure(figsize=(13,5.4),layout='constrained'); FigureCanvasAgg(fig)
    for ax,values,normalized in zip(fig.subplots(1,2),[cm,cm/cm.sum(1,keepdims=True)],[False,True]):
        im=ax.imshow(values,cmap='Blues',vmin=0,vmax=1 if normalized else cm.max())
        for i,j in np.ndindex(cm.shape):
            v=values[i,j]; ax.text(j,i,f'{v:.0%}' if normalized else str(v),ha='center',va='center',fontsize=8,color='white' if v>im.norm.vmax*.55 else '#15212a')
        ax.set(xticks=range(len(classes)),yticks=range(len(classes)),xticklabels=classes,yticklabels=classes,xlabel='Predicted genre',ylabel='True genre',title='Row-normalized' if normalized else 'Counts')
        ax.tick_params(axis='x',labelrotation=45)
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle(title)
    return fig


def roc_figure(table, classes, title):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(8,5.3),layout='constrained'); FigureCanvasAgg(fig); ax=fig.subplots()
    y=table.class_id.to_numpy()
    for i,name in enumerate(classes):
        fpr,tpr,_=roc_curve(y==i,table[f'prob_{i}']); auc=roc_auc_score(y==i,table[f'prob_{i}'])
        ax.plot(fpr,tpr,label=f'{name} ({auc:.3f})',linewidth=1.5)
    ax.plot([0,1],[0,1],'--',color='gray',label='Chance')
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate',title=title)
    ax.legend(loc='lower right',fontsize=8,ncol=2); ax.grid(alpha=.2)
    return fig


def verify_cached(context, output):
    result=load_json(output/'evaluation_summary.json')
    require(result['identity']==context.identity and result['status']=='evaluated','Existing evaluation belongs to a different experiment')
    files={'test_segments.csv','test_recordings.csv','segment_per_class.csv','recording_per_class.csv','segment_confusion.csv','recording_confusion.csv','segment_confusion.png','recording_confusion.png','recording_roc.png','development_comparison.csv','development_fold_metrics.csv','development_oof_metrics.csv'}
    require(files.issubset(result['fingerprints']),'Incomplete evaluation fingerprints')
    for name in files:
        require(file_sha256(output/name)==result['fingerprints'][name],f'Evaluation artifact integrity failure: {name}')
    return result


def evaluate_independent_test(context):
    """Evaluate the selected published model once; reuse verified results on rerun."""
    data=context.data; run=context.run_dir; final=run/'final_model'; output=run/'evaluation'
    if output.exists():
        result=verify_cached(context,output)
        print(f'Reusing verified independent evaluation: {output}',flush=True)
        return output,result
    test=data.metadata.loc[data.metadata.protocol_b_partition.eq('test'),'feature_index'].to_numpy(dtype=np.int64)
    dev=data.development; classes=data.class_mapping['classes']; groups=data.metadata.acoustic_group_id
    require(len(test)==1390 and data.metadata.iloc[test].recording_id.nunique()==139 and len(np.intersect1d(test,dev))==0
            and len(set(groups.iloc[test])&set(groups.iloc[dev]))==0,'Invalid independent test membership')
    require(data.metadata.iloc[test].groupby('recording_id').size().eq(10).all(),'Incomplete test recordings')
    require(file_sha256(data.manifest_path)==data.manifest_hash and file_sha256(final/'best_model.keras')==context.identity['final_model_sha256'],'Dataset/model changed since validation')
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.mixed_precision.set_global_policy('float32')
    model=tf.keras.models.load_model(final/'best_model.keras',compile=False)
    try:
        require(tuple(model.input_shape[1:])==data.input_shape and model.output_shape[-1]==data.num_classes
                and model.count_params()==context.final_metadata['parameters'],'Loaded model incompatible with final metadata')
        ds=make_tf_dataset(data.features,data.targets,test,context.normalization,context.selection['batch_size'],shuffle=False)
        start=perf_counter(); probabilities=model.predict(ds,verbose=0); seconds=perf_counter()-start
        segments,recordings,scores=prediction_tables(data.metadata,data.targets,test,probabilities,data.num_classes)
    finally:
        del model
        tf.keras.backend.clear_session()
    # Publish atomically only after all tables and plots are written.
    temp=run/f'evaluation_pending_{utc_stamp()}'
    temp.mkdir()
    try:
        context.comparison.to_csv(temp/'development_comparison.csv',index=False)
        context.fold_metrics.to_csv(temp/'development_fold_metrics.csv',index=False)
        pd.DataFrame([{'architecture':a,**v[2]} for a,v in context.oof.items()]).to_csv(temp/'development_oof_metrics.csv',index=False)
        for level,table in [('segment',segments),('recording',recordings)]:
            annotated_predictions(table,classes).to_csv(temp/f'test_{level}s.csv',index=False)
            per_class_metrics(table,classes).to_csv(temp/f'{level}_per_class.csv',index=False)
            cm=confusion_matrix(table.class_id,table[[f'prob_{i}' for i in range(len(classes))]].to_numpy().argmax(1),labels=np.arange(len(classes)))
            pd.DataFrame(cm,index=pd.Index(classes,name='true_genre'),columns=classes).to_csv(temp/f'{level}_confusion.csv')
            fig=confusion_figure(table,classes,f'Independent test — {level} level'); fig.savefig(temp/f'{level}_confusion.png',dpi=150); fig.clear()
        fig=roc_figure(recordings,classes,'Independent test — recording-level ROC (one-vs-rest)'); fig.savefig(temp/'recording_roc.png',dpi=150); fig.clear()
        result={'status':'evaluated','created_at_utc':utc_stamp(),'identity':context.identity,'selected_architecture':context.selection['selected_architecture'],
                'test_segments':len(segments),'test_recordings':len(recordings),'test_acoustic_groups':int(groups.iloc[test].nunique()),
                'aggregation':'mean_class_probabilities','metrics':scores,'batch_prediction_seconds':seconds,
                'timing_scope':'Batch prediction including dataset iteration and saved-feature normalization, not WAV decoding or end-to-end inference',
                'fingerprints':{p.name:file_sha256(p) for p in temp.iterdir() if p.is_file()}}
        save_json(result,temp/'evaluation_summary.json')
        require(file_sha256(data.manifest_path)==data.manifest_hash and file_sha256(final/'best_model.keras')==context.identity['final_model_sha256'],'Model/data changed during evaluation')
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True)
        raise
    print(f'Independent evaluation saved: {output}',flush=True)
    return output,result
