"""Recreate the poster's selected Random Forest model without test-set leakage.
Run from repository root: python src/train_demo.py --data data/creditcard.csv
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
FEATURES=['Time']+[f'V{i}' for i in range(1,29)]+['Amount']

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data/creditcard.csv',help='Input Kaggle creditcard.csv')
    ap.add_argument('--trees',default=200,type=int)
    args=ap.parse_args()
    path=Path(args.data)
    if not path.exists():
        raise SystemExit('Dataset missing. Download Kaggle mlg-ulb/creditcardfraud and put csv into data/creditcard.csv')
    df=pd.read_csv(path)
    if not set(FEATURES+['Class']).issubset(df.columns):
        raise SystemExit('Expected Time, V1..V28, Amount and Class columns')
    X=df[FEATURES]
    y=df['Class']
    # The same exact splits and random seeds as submitted notebook.
    X_train,X_temp,y_train,y_temp=train_test_split(X,y,test_size=0.30,stratify=y,random_state=42)
    X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=0.50,stratify=y_temp,random_state=42)
    scaler=StandardScaler()
    def scale(frame,fit=False):
        frame=frame.copy()
        frame[['Time','Amount']]=scaler.fit_transform(frame[['Time','Amount']]) if fit else scaler.transform(frame[['Time','Amount']])
        return frame
    X_train_scaled=scale(X_train,fit=True)
    X_val_scaled=scale(X_val)
    X_test_scaled=scale(X_test)
    print('Training random forest on',len(X_train),'rows...',flush=True)
    model=RandomForestClassifier(n_estimators=args.trees,random_state=42,n_jobs=min(os.cpu_count() or 2,4))
    model.fit(X_train_scaled,y_train)
    validation_proba=model.predict_proba(X_val_scaled)[:,1]
    # Same threshold grid as original notebook. Tune ONLY on validation split.
    thresholds=np.arange(0.05,0.96,0.01)
    f1s=[f1_score(y_val,validation_proba>=t,zero_division=0) for t in thresholds]
    threshold=float(thresholds[int(np.argmax(f1s))])
    test_proba=model.predict_proba(X_test_scaled)[:,1]
    predictions=test_proba>=threshold
    metrics={'model':'RandomForestClassifier','n_estimators':args.trees,'threshold':round(threshold,4),
             'precision':float(precision_score(y_test,predictions)),'recall':float(recall_score(y_test,predictions)),
             'f1':float(f1_score(y_test,predictions)),'roc_auc':float(roc_auc_score(y_test,test_proba)),
             'pr_auc':float(average_precision_score(y_test,test_proba)),
             'confusion_matrix':confusion_matrix(y_test,predictions).tolist(),
             'split':{'train':len(X_train),'validation':len(X_val),'test':len(X_test)},
             'sklearn_version':sklearn.__version__,
             'run_utc':datetime.now(timezone.utc).isoformat()}
    (ROOT/'models').mkdir(exist_ok=True)
    (ROOT/'examples').mkdir(exist_ok=True)
    artifact={'model':model,'scaler':scaler,'features':FEATURES,'threshold':threshold,
              'sklearn_version':sklearn.__version__}
    joblib.dump(artifact,ROOT/'models'/'fraud_random_forest.joblib',compress=3)
    (ROOT/'models'/'metrics.json').write_text(json.dumps(metrics,indent=2))
    # Only held-out examples. Examples retain their true labels for transparent demonstration.
    rows=pd.DataFrame(X_test).copy()
    rows['Class']=y_test.astype(int)
    rows['predicted_Class']=predictions.astype(int)
    rows['fraud_probability']=test_proba
    cases=[]
    for cls in [1,0]:
        chosen=rows[(rows['Class']==cls)&(rows['predicted_Class']==cls)].head(4)
        cases.append(chosen)
    pd.concat(cases).to_csv(ROOT/'examples'/'demo_cases.csv',index=False)
    print(json.dumps(metrics,indent=2),flush=True)
    print('Saved models/fraud_random_forest.joblib and examples/demo_cases.csv',flush=True)

if __name__=='__main__':main()
