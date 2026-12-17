"""Independent baseline benchmark using the same three feature names as the demo.

This does not identify or replace the deployed model.pkl.
Run: python evaluate_baseline.py customer_churn.csv
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score

df = pd.read_csv(sys.argv[1])
features = ["tenure","MonthlyCharges","TotalCharges"]
X = df[features].apply(pd.to_numeric, errors="coerce")
y = df.Churn.map({"No":0,"Yes":1})
assert y.notna().all()
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
models = {
    "Logistic regression": make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)),
    "Random forest": make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1))
}
print(f"Rows: {len(df)} | Churn: {sum(y)} | Holdout: {len(y_test)} | Missing TotalCharges: {X.TotalCharges.isna().sum()}")
print("Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC")
for name, model in models.items():
    model.fit(X_train,y_train)
    probability=model.predict_proba(X_test)[:,1]
    for threshold in [.50,.55]:
        pred=(probability>threshold).astype(int)
        values=[accuracy_score(y_test,pred),precision_score(y_test,pred,zero_division=0),recall_score(y_test,pred),f1_score(y_test,pred),roc_auc_score(y_test,probability)]
        print(f"{name} | {threshold:.2f} | "+" | ".join(f"{x:.4f}" for x in values))
rate=df.groupby("Contract").Churn.apply(lambda x:(x=="Yes").mean()*100).sort_values()
fig,ax=plt.subplots(figsize=(9,4.4),facecolor="#f3f6f9")
bars=ax.barh(rate.index,rate.values,color=["#8cabc3","#5a91ae","#147d86"])
ax.bar_label(bars,fmt="%.1f%%",padding=5)
ax.set_xlim(0,rate.max()*1.28)
ax.set_title("Churn prevalence by contract type",loc="left",weight="bold",fontsize=16)
ax.set_xlabel("Customers labelled Churn = Yes (%)")
ax.spines[["top","right","left"]].set_visible(False)
ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True)
fig.text(.12,.01,"Original historical dataset | Descriptive association, not a causal effect",color="#536a7d",fontsize=10)
fig.tight_layout(rect=[0,.05,1,1])
fig.savefig("churn_insights.png",dpi=140,bbox_inches="tight",facecolor=fig.get_facecolor())
