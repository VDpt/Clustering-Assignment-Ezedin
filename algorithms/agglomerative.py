"""Agglomerative clustering: bottom-up hierarchical merging."""
from sklearn.cluster import AgglomerativeClustering
def fit(X):
    model=AgglomerativeClustering(n_clusters=3,linkage="ward")
    return model.fit_predict(X),model
