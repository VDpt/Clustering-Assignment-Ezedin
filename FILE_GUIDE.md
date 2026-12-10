# File Guide

- `algorithms/common.py`: shared dataset loading, standardization, evaluation and CSV export.
- `algorithms/kmeans.py`: centroid-based K-Means implementation.
- `algorithms/kmedoids.py`: representative-point K-Medoids with PAM-style swaps.
- `algorithms/agglomerative.py`: bottom-up hierarchical clustering with Ward linkage.
- `algorithms/divisive.py`: top-down bisecting K-Means demonstration.
- `algorithms/dbscan.py`: density-based DBSCAN.
- `algorithms/hdbscan.py`: hierarchical density-based HDBSCAN.
- `algorithms/gaussian_mixture.py`: probabilistic Gaussian Mixture Model.
- `algorithms/spectral.py`: graph-based Spectral Clustering.
- `algorithms/run_all.py`: executes all eight methods and generates comparison outputs and figures.
- `algorithms/worked_example.py`: prints a hand-calculated centroid and distance example.
- `data/students.csv`: 190-row simulated learning-engagement dataset; not real student records.
- `results/algorithm_comparison.csv`: internal evaluation metrics for each method.
- `results/cluster_profiles.csv`: original-scale feature means by algorithm and cluster.
- `results/individual_assignments/`: one student-to-cluster CSV per method.
- `results/run_summary.json`: run metadata.
- `figures/`: PCA comparison and metric heatmap.
- `Assignment_Report.pdf`: separate academic report included in this submission archive.
- `README.md`: full written assignment, methods, formulas, examples, results and references.
- `requirements.txt`: Python dependencies.
- `.gitignore`: excludes environments, caches and temporary notebook files.

Run from the project root with `python algorithms/run_all.py`.
