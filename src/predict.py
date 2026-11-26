"""Offline CLI fallback demo. Run: python src/predict.py examples/demo_cases.csv"""
import argparse
from pathlib import Path
import joblib
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',nargs='?',default=str(ROOT/'examples'/'demo_cases.csv'))
    args=parser.parse_args()
    bundle=joblib.load(ROOT/'models'/'fraud_random_forest.joblib')
    df=pd.read_csv(args.csv)
    missing=[c for c in bundle['features'] if c not in df]
    if missing: raise SystemExit(f'Missing columns: {missing}')
    X=df[bundle['features']].copy()
    X[['Time','Amount']]=bundle['scaler'].transform(X[['Time','Amount']])
    risk=bundle['model'].predict_proba(X)[:,1]
    result=pd.DataFrame({'fraud_probability':risk,'predicted_Class':(risk>=bundle['threshold']).astype(int)})
    if 'Class' in df: result.insert(0,'true_Class',df['Class'].astype(int))
    print(f'Random Forest threshold: {bundle["threshold"]:.2f}')
    print(result.to_string(index=False))

if __name__=='__main__': main()
