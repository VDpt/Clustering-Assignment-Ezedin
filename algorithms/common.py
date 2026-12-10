"""Shared data, scaling, evaluation and output utilities."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
ROOT=Path(__file__).resolve().parents[1]
DATA_PATH=ROOT/"data"/"students.csv"
RESULTS=ROOT/"results"
FEATURES=["attendance_rate","assignment_submission_rate","lms_sessions_per_week","assessment_average"]
def load_data():
    df=pd.read_csv(DATA_PATH)
    if df[FEATURES].isna().any().any(): raise ValueError("Missing values found in clustering features.")
    scaler=StandardScaler(); X=scaler.fit_transform(df[FEATURES].astype(float))
    return df, X, scaler
def save_assignments(df, labels, name):
    out=df[["student_id"]].copy(); out["cluster"]=np.asarray(labels,dtype=int)
    out.to_csv(RESULTS/"individual_assignments"/f"{name}.csv",index=False)
    return out
def evaluate(X, labels):
    labels=np.asarray(labels); valid=labels!=-1; unique=np.unique(labels[valid]); n_noise=int((labels==-1).sum())
    if len(unique)<2 or valid.sum()<=len(unique): return {"silhouette":np.nan,"davies_bouldin":np.nan,"calinski_harabasz":np.nan,"n_clusters":len(unique),"noise_points":n_noise}
    return {"silhouette":float(silhouette_score(X[valid],labels[valid])),"davies_bouldin":float(davies_bouldin_score(X[valid],labels[valid])),"calinski_harabasz":float(calinski_harabasz_score(X[valid],labels[valid])),"n_clusters":len(unique),"noise_points":n_noise}
