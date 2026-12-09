"""Train a frozen Protocol B plan independently of Jupyter."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import platform
from importlib.metadata import version, PackageNotFoundError
from src.data_loader import load_json, load_training_data
from src.model_io import save_json, utc_stamp
from src.config import validate_plan
from src.integrity import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,help='Resume a frozen script experiment directory')
    parser.add_argument('--config',type=Path,default=Path('configs/protocol_b_50.json'),help='Plan for a new experiment')
    parser.add_argument('--hours',type=float,default=9.5,help='Remaining wall-clock budget for this invocation')
    parser.add_argument('--final-reserve-minutes',type=float,default=90.0,help='Reserved final fitting allowance')
    parser.add_argument('--check-only',action='store_true',help='Validate data and synthetic model save/load; do not train on dataset')
    args = parser.parse_args()
    if not 0 < args.final_reserve_minutes < args.hours*60:
        parser.error('Final reserve must be positive and smaller than total budget')
    project = Path(__file__).resolve().parent
    start = perf_counter()
    data = load_training_data(project)
    import tensorflow as tf
    from src.experiments import run_experiment
    for gpu in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError as err: print(err,flush=True)
    tf.keras.mixed_precision.set_global_policy('float32')
    if args.run_dir:
        run_dir = args.run_dir.resolve()
        plan = load_json(run_dir/'experiment_config.json')
    else:
        config_path = args.config.resolve()
        plan = load_json(config_path)
        # A notebook benchmark is optional. Only matching evidence can replace the prior timing estimate.
        report_path = project/'artifacts/benchmark/protocol_b_50/benchmark_summary.json'
        if report_path.is_file():
            report = load_json(report_path)
            if (report.get('dataset_manifest_sha256') == data.manifest_hash
                    and report.get('config_sha256') == file_sha256(config_path)
                    and report.get('both_fixed_batch_tests_passed')
                    and isinstance(report.get('estimated_total_hours'), (int, float))
                    and report['estimated_total_hours'] > 0):
                plan['planning']['estimated_total_hours'] = report['estimated_total_hours']
                plan['planning']['basis'] = 'Matching current notebook benchmark; 25% margin and 600 seconds overhead'
                plan['planning'].pop('estimated_cv_hours', None)
                plan['planning'].pop('estimated_final_hours', None)
            else:
                print('WARNING: matching current benchmark readiness was not demonstrated; prior estimate retained.', flush=True)
        plan['dataset_version'] = data.manifest['dataset_version']
        plan['dataset_manifest_sha256'] = data.manifest_hash
        packages = {'TensorFlow':'tensorflow','Keras':'keras','NumPy':'numpy','Pandas':'pandas','Scikit-learn':'scikit-learn',
                    'Librosa':'librosa','SoundFile':'soundfile','Matplotlib':'matplotlib','Seaborn':'seaborn','SciPy':'scipy'}
        software = {'Python':platform.python_version()}
        for k,p in packages.items():
            try: software[k] = version(p)
            except PackageNotFoundError: software[k] = 'Not installed'
        plan['software_versions'] = software
        run_dir = project/'artifacts/models'/f'protocol_B_{utc_stamp()}'
    if not run_dir.is_relative_to(project):
        raise ValueError('Experiment directory must be inside project')
    if plan['protocol'] != 'B' or plan['dataset_manifest_sha256'] != data.manifest_hash or plan['dataset_version'] != data.manifest['dataset_version']:
        raise ValueError('Plan does not match validated dataset')
    validate_plan(plan)
    cfg = plan['training_config']
    if tuple(cfg['input_shape']) != data.input_shape or cfg['num_classes'] != data.num_classes or cfg['max_epochs'] != plan['max_epochs']:
        raise ValueError('Plan dimensions or epoch cap mismatch')
    if plan['independent_test_used_for_development'] or plan['checkpoint_monitor']!='val_loss':
        raise ValueError('Invalid independent-test/checkpoint policy')
    models = plan['models']
    if not models or len(set(models)) != len(models) or set(models) != set(plan['batch_sizes']) or not set(models).issubset(plan['model_configs']):
        raise ValueError('Invalid model or batch configuration')
    if cfg['selected_models'] != models or cfg['selected_protocol'] != 'B' or cfg['batch_sizes'] != plan['batch_sizes']:
        raise ValueError('Inconsistent frozen training configuration')
    if not isinstance(plan['max_epochs'], int) or plan['max_epochs'] <= 0 or any(not isinstance(v,int) or v <= 0 for v in plan['batch_sizes'].values()):
        raise ValueError('Invalid epoch cap or batch size')
    planning = plan.get('planning', {})
    if planning:
        print(f"Estimated total: {planning['estimated_total_hours']:.2f} h; planned final reserve: {planning['recommended_final_reserve_minutes']:.1f} min", flush=True)
        if planning['estimated_total_hours'] > args.hours or planning['recommended_final_reserve_minutes'] > args.final_reserve_minutes:
            print('WARNING: measured planning estimate exceeds the supplied time budget or final reserve. A complete comparison/refit is not guaranteed.',flush=True)
    if args.check_only:
        from src.benchmark import synthetic_integration_check
        for arch in plan['models']:
            result = synthetic_integration_check(data, plan, arch)
            print(result, flush=True)
        print('Checks passed; no predictive development training started.', flush=True)
        return
    if not args.run_dir:
        run_dir.mkdir(parents=True,exist_ok=False)
        save_json(plan,run_dir/'experiment_config.json')
    print('Experiment:',run_dir,flush=True)
    print('Plan:',plan['models'],'epochs:',plan['max_epochs'],'batches:',plan['batch_sizes'],flush=True)
    run_experiment(data,plan,run_dir,start+args.hours*3600,args.final_reserve_minutes*60)

if __name__ == '__main__':
    main()
