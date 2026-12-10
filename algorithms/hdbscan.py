"""HDBSCAN: hierarchical density clustering with stable cluster extraction."""
from sklearn.cluster import HDBSCAN
def fit(X):
    model=HDBSCAN(min_cluster_size=8,min_samples=4,cluster_selection_method="eom")
    return model.fit_predict(X),model
