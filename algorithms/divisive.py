"""Divisive clustering demonstration using recursive bisecting K-Means."""
import numpy as np
from sklearn.cluster import KMeans
def fit(X, k=3, random_state=42):
    clusters=[np.arange(len(X))]; next_seed=random_state
    while len(clusters)<k:
        # Split the currently most dispersed cluster into two children.
        candidates=[(np.sum((X[c]-X[c].mean(axis=0))**2),i) for i,c in enumerate(clusters) if len(c)>=2]
        if not candidates: break
        _,chosen=max(candidates); ids=clusters.pop(chosen)
        km=KMeans(n_clusters=2,n_init=10,random_state=next_seed).fit(X[ids]); next_seed+=1
        left=ids[km.labels_==0]; right=ids[km.labels_==1]
        clusters.extend([left,right])
    labels=np.empty(len(X),dtype=int)
    for label,ids in enumerate(clusters): labels[ids]=label
    return labels,{"clusters":clusters}
