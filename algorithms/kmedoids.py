"""K-Medoids using a PAM-style swap search; centers are actual observations."""
import numpy as np
from sklearn.metrics import pairwise_distances
def fit(X, k=3, random_state=42, max_iter=100):
    rng=np.random.default_rng(random_state); D=pairwise_distances(X,metric="euclidean")
    medoids=rng.choice(len(X),size=k,replace=False)
    def cost(m): return D[:,m].min(axis=1).sum()
    best=cost(medoids)
    for _ in range(max_iter):
        improved=False
        for pos in range(k):
            for candidate in range(len(X)):
                if candidate in medoids: continue
                trial=medoids.copy(); trial[pos]=candidate; c=cost(trial)
                if c < best-1e-10: medoids,best,improved=trial,c,True
        if not improved: break
    labels=D[:,medoids].argmin(axis=1)
    return labels, {"medoid_indices":medoids,"medoids":X[medoids],"inertia":float(best)}
