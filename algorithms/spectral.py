"""Spectral clustering: partitions a nearest-neighbor similarity graph."""
from sklearn.cluster import SpectralClustering
def fit(X, random_state=42):
    model=SpectralClustering(n_clusters=3,affinity="nearest_neighbors",n_neighbors=10,assign_labels="kmeans",n_init=10,random_state=random_state)
    return model.fit_predict(X),model
