"""Streamlit demonstration for held-out, anonymized credit card transactions."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).parent
st.set_page_config(page_title='Fraud Detection ML Demo',page_icon='💳',layout='wide')
st.title('💳 Credit Card Fraud Detection')
st.caption('ML course project · highly imbalanced binary classification · anonymized ULB dataset')
model_path=ROOT/'models'/'fraud_random_forest.joblib'
if not model_path.exists():
    st.error('Saved model not found. Run: python src/train_demo.py --data data/creditcard.csv')
    st.stop()
@st.cache_resource
def get_bundle():return joblib.load(model_path)
bundle=get_bundle()
threshold=float(bundle['threshold'])
st.info(f'Final Random Forest · threshold = {threshold:.2f} (selected using validation data only)')
st.write('Predict from held-out sample rows or upload a CSV with **Time, V1–V28, Amount** columns. This is a research demonstration, not a deployed banking system.')
example=ROOT/'examples'/'demo_cases.csv'
tab1,tab2=st.tabs(['Demo cases','Upload your CSV'])
with tab1:
    if not example.exists():
        st.warning('Example file missing. Generate it with src/train_demo.py')
        demo=None
    else:
        cases=pd.read_csv(example)
        selection=st.selectbox('Choose held-out transaction',range(len(cases)),format_func=lambda i:f'Case {i+1}: actual {"Fraud" if cases.loc[i,"Class"]==1 else "Genuine"}')
        demo=cases.iloc[[selection]].copy()
with tab2:
    f=st.file_uploader('Select CSV',type='csv')
    uploaded=pd.read_csv(f) if f else None
    if uploaded is not None:
        st.write('Preview',uploaded.head(5))

def infer(df):
    missing=[x for x in bundle['features'] if x not in df.columns]
    if missing:
        st.error('Missing features: '+', '.join(missing));return
    X=df[bundle['features']].copy()
    X[['Time','Amount']]=bundle['scaler'].transform(X[['Time','Amount']])
    probabilities=bundle['model'].predict_proba(X)[:,1]
    out=pd.DataFrame({'fraud_risk_score':np.round(probabilities,4),'prediction':np.where(probabilities>=threshold,'Fraud alert','Genuine')})
    if 'Class' in df:
        out.insert(0,'true_label',np.where(df['Class'].to_numpy()==1,'Fraud','Genuine'))
    st.dataframe(out,use_container_width=True,hide_index=True)
    counts=out['prediction'].value_counts().to_dict()
    c1,c2=st.columns(2)
    c1.metric('Fraud alerts',counts.get('Fraud alert',0))
    c2.metric('Flagged %',f'{100*counts.get("Fraud alert",0)/len(out):.1f}%')
    st.caption('A risk score is a model output, not a verified probability of criminal activity. False positives and false negatives remain possible.')
with tab1:
    if demo is not None:
        st.subheader('Held-out example prediction')
        infer(demo)
with tab2:
    if uploaded is not None:
        st.subheader('Batch prediction')
        infer(uploaded)
with st.expander('Research results from the supplied project notebook'):
    st.write('Test split: 42,722 transactions; 74 frauds. Selected Random Forest confusion matrix: TN 42,645, FP 3, FN 14, TP 60.')
    st.write('F1 = 0.8759, precision = 0.9524, recall = 0.8108. PR-AUC = 0.8262.')
