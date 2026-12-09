"""Protocol B orchestration, cross-validation comparison and refit selection."""
from time import perf_counter
import numpy as np
import pandas as pd
from .model_io import verified_fold, save_json
from .training import train_fold, history_table, refit


def collect_folds(run_dir,plan):
    results = []
    for architecture in plan['models']:
        for i in range(1,6):
            r = verified_fold(run_dir/architecture/f'fold_{i}')
            if r is not None:
                if r['architecture'] != architecture or r['fold'] != i:
                    raise ValueError('Fold identity mismatch')
                results.append(r)
    return results


def compare_folds(results,plan,run_dir):
    frame = pd.DataFrame([{k:v for k,v in r.items() if k != 'fingerprints'} for r in results])
    frame.to_csv(run_dir/'fold_metrics.csv',index=False)
    complete = [a for a in plan['models'] if {r['fold'] for r in results if r['architecture']==a} == set(range(1,6))]
    if set(complete) != set(plan['models']):
        raise RuntimeError('Both architectures must complete all five folds before comparative selection and final fitting. Verified folds and partial histories are retained; resume the same plan.')
    metrics = frame.loc[frame.architecture.isin(complete)]
    cols = [c for c in metrics if c.startswith(('segment_','recording_'))]
    comparison = metrics.groupby('architecture')[cols].agg(['mean','std'])
    comparison.columns = [f'{m}_{s}' for m,s in comparison.columns]
    comparison = comparison.reset_index()
    comparison['parameters'] = comparison.architecture.map(metrics.groupby('architecture').parameters.first())
    comparison = comparison.sort_values(['recording_macro_f1_mean','recording_accuracy_mean','parameters','architecture'],ascending=[False,False,True,True])
    comparison.to_csv(run_dir/'architecture_comparison.csv',index=False)
    arch = str(comparison.iloc[0].architecture)
    selected = [r for r in results if r['architecture']==arch]
    epochs = int(np.median([r['best_epoch'] for r in selected]))
    histories = [history_table(run_dir/arch/f"fold_{r['fold']}"/r['attempt']/'training_history.csv').lr_used.to_numpy(dtype=float) for r in selected]
    schedule = [float(np.median([h[min(e,len(h)-1)] for h in histories])) for e in range(epochs)]
    selection = {'selected_architecture':arch,'eligible_architectures':complete,
                 'excluded_incomplete_architectures':[a for a in plan['models'] if a not in complete],
                 'selection_metric':'mean_recording_macro_f1','final_epochs':epochs,'final_learning_rates':schedule,
                 'batch_size':plan['batch_sizes'][arch],'best_fold_epochs':[r['best_epoch'] for r in selected],
                 'independent_test_evaluated':False}
    return comparison,selection


def plot_curves(results,complete,run_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for arch in complete:
        fig,axes = plt.subplots(1,2,figsize=(10,3.5))
        for r in (r for r in results if r['architecture']==arch):
            h = history_table(run_dir/arch/f"fold_{r['fold']}"/r['attempt']/'training_history.csv')
            for ax,metric in zip(axes,['loss','accuracy']):
                line, = ax.plot(h.epoch_number,h[f'val_{metric}'],label=f"Fold {r['fold']}")
                ax.plot(h.epoch_number,h[metric],linestyle='--',color=line.get_color(),alpha=.55)
                ax.set(xlabel='Epoch',ylabel=metric.capitalize(),title=f'{metric.capitalize()} (solid: validation)')
        axes[0].legend(fontsize=8); fig.suptitle(arch); fig.tight_layout()
        fig.savefig(run_dir/f'{arch}_learning_curves.png',dpi=140); plt.close(fig)


def run_experiment(data,plan,run_dir,deadline,reserve_seconds):
    start = perf_counter()
    cv_deadline = deadline-reserve_seconds
    # A published final bundle freezes model selection. Do not silently add folds.
    final_marker = run_dir/'final_model/model_metadata.json'
    if not final_marker.exists():
        for arch in plan['models']:
            for fold in data.folds:
                if verified_fold(run_dir/arch/f'fold_{fold[0]}') is not None:
                    print(f'Reusing verified {arch} fold {fold[0]}',flush=True)
                    continue
                if perf_counter() >= cv_deadline:
                    break
                result = train_fold(data,plan,run_dir,arch,fold,cv_deadline)
                pd.DataFrame([{k:v for k,v in r.items() if k!='fingerprints'} for r in collect_folds(run_dir,plan)]).to_csv(run_dir/'fold_metrics.csv',index=False)
                if result is None:
                    break
            if perf_counter() >= cv_deadline:
                break
    results = collect_folds(run_dir,plan)
    comparison,selection = compare_folds(results,plan,run_dir)
    if final_marker.exists():
        from .data_loader import load_json
        if load_json(run_dir/'model_selection.json') != selection:
            raise RuntimeError('Final selection differs from existing published bundle')
    save_json(selection,run_dir/'model_selection.json')
    print(comparison[['architecture','recording_macro_f1_mean','recording_macro_f1_std','recording_accuracy_mean']].to_string(index=False),flush=True)
    print('Selected:',selection['selected_architecture'],'Final epochs:',selection['final_epochs'],flush=True)
    meta = refit(data,plan,selection,run_dir,deadline)
    winner = comparison.iloc[0]
    summary = {'protocol':'B','planned_architectures':plan['models'],'completed_architectures':selection['eligible_architectures'],
               'completed_development_folds':len(results),'selected_architecture':selection['selected_architecture'],
               'recording_macro_f1_mean':float(winner.recording_macro_f1_mean),'recording_macro_f1_std':float(winner.recording_macro_f1_std),
               'recording_accuracy_mean':float(winner.recording_accuracy_mean),'final_model_status':meta['status'],
               'final_epochs':meta['completed_epochs'],'session_hours':(perf_counter()-start)/3600,
               'final_model_path':str((run_dir/'final_model/best_model.keras').relative_to(data.project)),
               'independent_test_evaluated':False}
    save_json(summary,run_dir/'development_summary.json')
    plot_curves(results,selection['eligible_architectures'],run_dir)
    print('Final verified model:',run_dir/'final_model/best_model.keras',flush=True)
