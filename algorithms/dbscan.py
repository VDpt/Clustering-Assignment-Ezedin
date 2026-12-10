"""DBSCAN: expands dense neighborhoods and marks sparse points as noise."""
from sklearn.cluster import DBSCAN
def fit(X):
    model=DBSCAN(eps=0.55,min_samples=5)
    return model.fit_predict(X),model
