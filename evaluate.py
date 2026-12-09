"""Evaluate the frozen final Protocol B model without training or tuning."""
import argparse
from pathlib import Path
import pandas as pd
from src.evaluation import load_context, evaluate_independent_test


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True,help='Completed experiment directory under artifacts/models')
    parser.add_argument('--check-only',action='store_true',help='Verify development and published model artifacts without predicting the test set')
    args=parser.parse_args()
    context=load_context(Path(__file__).resolve().parent,args.run_dir)
    print(context.comparison[['architecture','recording_macro_f1_mean','recording_macro_f1_std','recording_accuracy_mean']].to_string(index=False))
    print('Selected architecture:',context.selection['selected_architecture'])
    if args.check_only:
        print('Checks passed. No independent test predictions performed.')
        return
    output,result=evaluate_independent_test(context)
    print(pd.Series(result['metrics']).to_string())
    print('Results:',output)

if __name__=='__main__':
    main()
