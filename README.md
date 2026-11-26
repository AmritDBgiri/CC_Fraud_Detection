# Credit Card Fraud Detection with Imbalanced Learning

**Authors:** Amrit Kumar Giri (M26ECC001)  
**Course:** Machine Learning · IIT Jodhpur.  
**Dataset:** [ULB / Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Research question
Which class imbalance strategy balances fraud recall and false alarms on rare-fraud transactions?

## Reported results from original submitted notebook
| Model | Decision threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.12 | 0.8030 | 0.7162 | 0.7571 | 0.9574 | 0.7497 |
| Random Forest | 0.48 | 0.9524 | 0.8108 | **0.8759** | 0.9300 | 0.8262 |
| XGBoost | 0.48 | 0.9508 | 0.7838 | 0.8593 | 0.9594 | **0.8308** |
| XGBoost + class weight | 0.95 | 0.8939 | 0.7973 | 0.8429 | 0.9673 | 0.8243 |
| XGBoost + SMOTE | 0.95 | 0.7838 | 0.7838 | 0.7838 | 0.9670 | 0.8134 |

Selected model: Random Forest with threshold 0.48. Test confusion matrix: **TN 42,645; FP 3; FN 14; TP 60**. Note that XGBoost is marginally better at *ranking* fraud cases by PR-AUC, but Random Forest has the best F1 at its validation-selected threshold.

## Setup in VS Code / terminal

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
mkdir data
# Download creditcard.csv from Kaggle and place in data/
python src/train_demo.py --data data/creditcard.csv
python src/predict.py examples/demo_cases.csv
streamlit run app.py
```

**Important**: Training the 200-tree Random Forest is the slow step. Do it **before** your viva, not during the demonstration. Commit the small serialized model only if its size fits your GitHub limits, else link an external artifact and provide instructions to regenerate it. Do not submit the full 144 MB dataset in the repository.

## Reproducible evaluation protocol
- `train_test_split` with `stratify=y`, `random_state=42`: 70% training, 15% validation, 15% test.
- Standardize `Time` and `Amount` fitted on training data only.
- SMOTE (for XGBoost + SMOTE experiment) is fitted on training data only.
- Tune the classification threshold on validation data (`0.05, 0.06, ..., 0.95`) by F1; evaluate fixed threshold once on held-out test data.
- Note: the project's stratified random split is not a transaction-time chronological evaluation; external generalization is limited.

## Directory overview
```
app.py                  # Optional Streamlit interactive demo
src/train_demo.py       # Refit and save selected Random Forest pipeline
src/predict.py          # No-browser CSV demo backup
models/                 # Saved trained model + metrics JSON (generated)
examples/demo_cases.csv # Tiny held-out demo examples (generated)
figures/                # Plot assets for paper/slides
docs/                   # CVPR-style report draft
slides/                 # Four-slide viva deck
```

## Reproducibility statement
Recreate training using the linked dataset, the pinned split seeds and configurations in the original notebook and training script. Random Forest model serialization depends on the scikit-learn version; if loading an artifact fails, rerun training with a matching environment. Results are from one stratified random split only, not a prospective banking trial.

## Ethical scope and caveat
The public dataset supplies anonymized PCA-derived features and binary transaction labels. It is historical (2013), does not support meaningful cardholder demographics/fairness tests, and is not representative of current banking operations. The application is for education only, **not** a live payment screening service.
