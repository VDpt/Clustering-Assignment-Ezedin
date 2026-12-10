"""Gaussian Mixture Model: probabilistic mixture of Gaussian components."""
from sklearn.mixture import GaussianMixture
def fit(X, random_state=42):
    model=GaussianMixture(n_components=3,covariance_type="full",n_init=5,random_state=random_state)
    model.fit(X); return model.predict(X),model
