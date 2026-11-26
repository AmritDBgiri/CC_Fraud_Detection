from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.dml import MSO_THEME_COLOR
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).parent
fig=ROOT/'figures';fig.mkdir(exist_ok=True)
models=['Log. Reg.','Random Forest','XGBoost','XGB + Weight','XGB + SMOTE']
f1=[.757143,.875912,.859259,.842857,.783784]
prauc=[.749688,.826153,.830804,.824328,.813446]
# Comparison plot
plt.figure(figsize=(9.5,4.5),dpi=180)
y=np.arange(len(models));w=.35
plt.barh(y-.19,f1,height=w,label='F1',color='#146C94')
plt.barh(y+.19,prauc,height=w,label='PR-AUC',color='#E7B55D')
plt.yticks(y,models,fontsize=11);plt.gca().invert_yaxis();plt.xlim(.6,1.0)
plt.xlabel('Score (higher is better)',fontsize=10);plt.legend(loc='lower right',frameon=False)
plt.grid(axis='x',alpha=.18)
for i,v in enumerate(f1):plt.text(v+.005,i-.19,f'{v:.3f}',va='center',fontsize=9)
for i,v in enumerate(prauc):plt.text(v+.005,i+.19,f'{v:.3f}',va='center',fontsize=9)
plt.tight_layout();plt.savefig(fig/'model_comparison.png',bbox_inches='tight',transparent=False);plt.close()

plt.figure(figsize=(4,3.4),dpi=180)
plt.imshow([[42645,3],[14,60]],cmap='Blues',vmin=0,vmax=42645)
plt.xticks([0,1],['Genuine','Fraud']);plt.yticks([0,1],['Genuine','Fraud']);plt.xlabel('Predicted');plt.ylabel('Actual')
for i,rr in enumerate([[42645,3],[14,60]]):
 for j,v in enumerate(rr):
  plt.text(j,i,f'{v:,}',ha='center',va='center',fontsize=15,fontweight='bold',color='white' if i==0 and j==0 else '#10253C')
plt.tight_layout();plt.savefig(fig/'random_forest_confusion.png',bbox_inches='tight');plt.close()

prs=Presentation();prs.slide_width=Inches(13.33);prs.slide_height=Inches(7.5)
NAVY=RGBColor(20,37,61);TEXT=RGBColor(34,49,70);MUTED=RGBColor(90,108,126)
BLUE=RGBColor(38,111,158);LITE=RGBColor(238,245,249);GOLD=RGBColor(228,169,64)
BG=RGBColor(251,252,254);GREEN=RGBColor(26,127,105)

def tb(sl,x,y,w,h,text,size=18,bold=False,color=TEXT,align=None):
 t=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=t.text_frame;tf.word_wrap=True
 tf.margin_left=Inches(.04);tf.margin_top=Inches(.03)
 p=tf.paragraphs[0];p.text=text;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color
 if align is not None:p.alignment=align
 return t

def rect(sl,x,y,w,h,fill,radius=False):
 sh=sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
 sh.fill.solid();sh.fill.fore_color.rgb=fill;sh.line.fill.background()
 return sh

def base(title,n):
 s=prs.slides.add_slide(prs.slide_layouts[6]);rect(s,0,0,13.33,7.5,BG)
 rect(s,0,0,13.33,.22,NAVY)
 tb(s,.55,.39,12.3,.49,title,29,True,NAVY)
 rect(s,.55,1.05,12.22,.035,RGBColor(210,224,233))
 tb(s,.57,7.08,11,.25,'Machine Learning Project · Credit Card Fraud Detection · IIT Jodhpur',11,False,MUTED)
 tb(s,12.18,7.08,.55,.25,str(n),11,False,MUTED,PP_ALIGN.RIGHT)
 return s

def bullet(s,x,y,text,size=18):
 rect(s,x,y+.13,.09,.09,GREEN,True)
 tb(s,x+.19,y,5.6,.76,text,size)

# slide 1
s=base('01   Problem and Research Question',1)
tb(s,.65,1.35,10.8,.75,'Detect rare fraudulent transactions without flooding users with false alarms.',24,True,TEXT)
for x,v,lab in [(.7,'284,807','Transactions'),(4.35,'492','Fraud cases'),(8.1,'0.172%','Fraud prevalence')]:
 rect(s,x,2.33,3.35,1.26,LITE,True);tb(s,x+.18,2.47,3,.43,v,30,True,BLUE)
 tb(s,x+.18,3.06,3,.32,lab,14,False,MUTED)
tb(s,.7,4.1,11.9,.35,'Why accuracy alone fails',22,True,NAVY)
tb(s,.7,4.6,11.8,1.25,'A classifier that predicts “genuine” for every transaction would be ≈99.83% accurate — while detecting zero fraud. We therefore focus on recall, precision, F1 and PR-AUC.',20)
rect(s,.7,6.15,11.95,.58,RGBColor(233,241,249),True)
tb(s,.94,6.23,11.45,.4,'Research question: Which imbalance strategy provides the best fraud-detection vs false-alert trade-off?',16,True,BLUE)

# slide2
s=base('02   Dataset, Method, and Reproducibility',2)
rect(s,.6,1.35,5.95,4.95,LITE,True)
tb(s,.85,1.6,5.45,.43,'Dataset',22,True,NAVY)
for i,text in enumerate(['ULB / Kaggle Credit Card Fraud Detection','30 inputs: Time, V1–V28, Amount','Binary target: Class (0 genuine, 1 fraud)','2013 anonymized European transactions','No missing values in supplied data']):
 bullet(s,.92,2.2+i*.66,text,17)
rect(s,6.78,1.35,5.95,4.95,RGBColor(244,247,249),True)
tb(s,7.0,1.6,5.3,.43,'Leakage-safe evaluation',22,True,NAVY)
for i,text in enumerate(['Stratified 70 / 15 / 15 train–val–test','Scale Time and Amount on train only','Fit SMOTE only within training data','Tune threshold by validation F1','One final evaluation on untouched test']):
 bullet(s,7.12,2.2+i*.66,text,17)
rect(s,.75,6.43,11.8,.42,RGBColor(232,246,240),True)
tb(s,1,6.48,11.4,.30,'Models: Logistic Regression · Random Forest · XGBoost · Weighted XGBoost · SMOTE + XGBoost',14,True,GREEN)

# slide3
s=base('03   Test Results and Model Selection',3)
s.shapes.add_picture(str(fig/'model_comparison.png'), Inches(.7), Inches(1.35),width=Inches(7.25))
s.shapes.add_picture(str(fig/'random_forest_confusion.png'), Inches(8.30), Inches(1.8),width=Inches(4.35))
rect(s,.72,5.88,12.0,.82,LITE,True)
tb(s,.95,6.00,11.65,.6,'Selected: Random Forest  |  Precision 95.2%  |  Recall 81.1%  |  F1 87.6%  |  60/74 frauds caught, 3 false alerts',18,True,NAVY)

# slide4
s=base('04   Working Demo, Contributions, and Limitations',4)
tb(s,.75,1.41,5.9,.44,'Live demonstration',22,True,NAVY)
for i,t in enumerate(['Load a held-out anonymized transaction','Apply saved training-only scaler','Predict fraud risk with Random Forest','Compare risk score with threshold 0.48','Show “Fraud alert” / “Genuine” decision']):
 bullet(s,.86,2.05+i*.65,t,17)
rect(s,7.12,1.55,5.34,2.20,LITE,True)
tb(s,7.4,1.76,4.8,.33,'Key contributions',21,True,BLUE)
tb(s,7.4,2.21,4.67,1.26,'• Controlled imbalance strategy comparison\n• Validation-based threshold tuning\n• Precision–recall trade-off reporting',16)
rect(s,7.12,3.97,5.34,2.14,RGBColor(250,246,238),True)
tb(s,7.4,4.18,4.7,.35,'Research limitations',21,True,NAVY)
tb(s,7.4,4.63,4.71,1.25,'• Only one historical dataset\n• Random split, not chronological\n• 14/74 frauds still missed\n• No live banking integration',16)
tb(s,.85,6.42,11.5,.33,'Demo command: streamlit run app.py      |      Backup: python src/predict.py examples/demo_cases.csv',15,True,GREEN)

out=ROOT/'slides'/'Fraud_Detection_Viva_4_Slides.pptx'
prs.save(out)
(ROOT/'slides'/'Viva_Speaker_Notes.md').write_text('''# 4-slide viva speaking notes (2–3 minutes)\n\n**Slide 1 — Problem (35 sec):** Our dataset has 284,807 transactions but just 492 frauds. Accuracy can be misleading because predicting all transactions as genuine gives about 99.83% accuracy but catches no fraud. We want high fraud detection with few false alarms.\n\n**Slide 2 — Method (40 sec):** We use Time, V1 to V28 and Amount. Class is the fraud label. We use stratified 70:15:15 train–validation–test split, scale Time and Amount based on training data only, and compare five models. SMOTE is applied only on training data, not before splitting. We tune decision thresholds on validation data, then report test results.\n\n**Slide 3 — Result (45 sec):** Random Forest gives our highest test F1, 0.8759, precision 0.9524 and recall 0.8108. Out of 74 fraudulent test examples, it catches 60 and misses 14; among 42,648 genuine examples, only three are incorrectly flagged. Note XGBoost has slightly higher PR-AUC (0.8308 versus 0.8262), so model selection depends on the metric.\n\n**Slide 4 — Demo (35 sec):** We load saved model and training-fitted scaler, choose a held-out transaction, calculate risk score and apply threshold 0.48. We did not use test labels for model selection. This is offline research and not a production payment system. Main limitations are old anonymized data, random splitting and 14 missed frauds.\n\n**Possible viva Q&A:**\n- **Why not accuracy?** Fraud is only 0.172% of transactions, so all-genuine prediction has deceptively high accuracy.\n- **What is SMOTE?** Creates synthetic minority-class examples using nearby minority examples; train split only.\n- **Why threshold 0.48?** Highest validation F1 for Random Forest on the grid 0.05–0.95.\n- **Why Random Forest if XGBoost PR-AUC is higher?** Our selected operating point prioritizes F1; XGBoost has slightly better ranking over all thresholds.\n- **What is FP?** Genuine transaction wrongly flagged, which costs manual review and inconvenience.\n- **What is FN?** Fraud not flagged, which can cause loss.\n- **Why just 30 inputs?** Time, V1–V28 and Amount; Class is output, not a feature.\n''')
print(out)
