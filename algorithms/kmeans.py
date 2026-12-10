"""K-Means: alternates nearest-centroid assignment and mean updates."""
from sklearn.cluster import KMeans
def fit(X, random_state=42):
    model=KMeans(n_clusters=3,init="k-means++",n_init=20,max_iter=300,random_state=random_state)
    return model.fit_predict(X), model
