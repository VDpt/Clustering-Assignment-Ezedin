# Eight Clustering Algorithm Families — Student Engagement Case Study

**Student:** Ezedin Mohammed  
**Student ID:** 0772/16  
**Section:** A  
**Department:** Software Engineering  
**University:** Wollo University

> **Scope note.** The lecturer's Slide 17 (printed page 15 in the supplied deck) introduces centroid-based (K-Means, K-Medoids), hierarchical (Agglomerative, Divisive), density-based (DBSCAN, HDBSCAN), model/distribution-based (Gaussian Mixture Models) and graph-based (Spectral Clustering) families. This repository turns those named examples into eight runnable demonstrations. The lecture introduces families and examples; the eight-script organization is an implementation scope, not a claim that the slide itself prescribes eight separate assignments.

## 1. Assignment purpose and scenario

Clustering is an unsupervised learning task: observations are grouped by similarity without a supplied target label. This project compares eight methods using one consistent educational scenario. A university learning-support team wants to explore patterns in student engagement using attendance rate, assignment submission rate, weekly learning-management-system (LMS) sessions and assessment average. The purpose is to understand how different algorithms define groups, not to grade or label individual students.

**Dataset notice:** `data/students.csv` contains 190 simulated records generated specifically for this exercise with a fixed random seed. It is synthetic practice data, not actual Wollo University student data and not evidence about real students. Student identifiers are artificial.

## 2. Concepts and mathematical foundations

A dataset is represented as a matrix $X\in\mathbb{R}^{n\times p}$, where $n$ is the number of observations and $p$ is the number of measured features. A cluster is a subset of observations considered similar under an algorithm's chosen representation and criterion. Because the features use different units and ranges, the project applies z-score standardization: $z_{ij}=(x_{ij}-\mu_j)/\sigma_j$. This gives each feature a comparable scale; it does not make outliers disappear or guarantee good clusters.

### 2.1 Centroid-based: K-Means

K-Means represents each group by its arithmetic-mean centroid. For cluster $C_k$, $\mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i$. It assigns each point to its nearest centroid, recomputes means, and repeats. Its objective is to minimize within-cluster sum of squares (WCSS): $\sum_{k=1}^{K}\sum_{x_i\in C_k}\|x_i-\mu_k\|^2$. It is efficient and a useful baseline for compact, separated numeric groups, but requires K and is sensitive to scaling, outliers and initialization.

### 2.2 Representative-point: K-Medoids

K-Medoids also partitions observations around K representatives, but each medoid is an actual data point. It minimizes the sum of dissimilarities from observations to their assigned medoids. This can make the representative easier to interpret and can be more robust to extreme values than a mean centroid, although medoid search is more computationally expensive. The implementation uses a PAM-style medoid-swap search.

### 2.3 Hierarchical: Agglomerative

Agglomerative clustering is bottom-up. Initially each observation is its own cluster; the algorithm repeatedly merges the closest pair according to a linkage rule until the requested number of groups remains. This project uses Ward linkage, which chooses merges that produce the smallest increase in within-cluster variance. A dendrogram can represent the hierarchy; the implementation returns a flat three-cluster cut.

### 2.4 Hierarchical: Divisive

Divisive clustering is top-down. It starts with all observations in one group and repeatedly splits a selected group. Here the demonstration uses bisecting K-Means: choose the cluster with the greatest within-cluster squared dispersion and divide it into two K-Means groups until three groups exist. This is one practical divisive strategy, not the only possible divisive algorithm.

### 2.5 Density-based: DBSCAN

DBSCAN defines clusters as connected dense regions separated by sparse areas. `eps` defines a neighborhood radius and `min_samples` defines the local point count required for a core point. It can discover irregular shapes and mark noise as label -1, without specifying K. Results depend on density settings and scaling; one global density threshold can struggle when groups have different densities.

### 2.6 Density-based: HDBSCAN

HDBSCAN extends density-based clustering by considering density structure across a range of neighborhood scales and extracting stable clusters. It can handle varying densities better than a single fixed-radius DBSCAN configuration and can label noise. `min_cluster_size` controls the smallest group considered a cluster; `min_samples` affects conservativeness.

### 2.7 Model/distribution-based: Gaussian Mixture Model

A Gaussian Mixture Model assumes observations arise from a weighted mixture of Gaussian probability distributions: $p(x)=\sum_{k=1}^{K}\pi_k\mathcal{N}(x\mid\mu_k,\Sigma_k)$, where weights sum to one. Parameters are commonly estimated by expectation-maximization. Unlike hard assignment methods, GMM estimates membership probabilities; this project reports the most likely component. It can model elliptical groups but depends on distributional assumptions and component count.

### 2.8 Graph-based: Spectral Clustering

Spectral clustering represents observations as a similarity graph. It constructs a graph Laplacian from pairwise similarities, uses selected eigenvectors to embed the graph, and clusters that representation. It can separate non-convex structures that centroid methods may miss, but graph construction and similarity parameters matter and memory/computation can grow quickly with dataset size.

## 3. Worked numerical examples

**Centroid update:** for three two-dimensional observations $(2,3)$, $(3,3)$ and $(3,4)$, the centroid is $((2+3+3)/3,(3+3+4)/3)=(2.67,3.33)$. A new point $(3,3.5)$ has Euclidean distance $\sqrt{(3-2.67)^2+(3.5-3.33)^2}\approx0.37$ from that centroid. In K-Means it would be compared with every centroid and assigned to the nearest one.

**Euclidean distance:** for standardized feature vectors $a$ and $b$, $d(a,b)=\sqrt{\sum_{j=1}^{p}(a_j-b_j)^2}$. Standardization is essential here because attendance and submission are rates, LMS activity is a count, and assessment is a score.

## 4. Methodology and reproducibility

The dataset contains 190 rows and four numeric features. `student_id` is retained for output traceability but excluded from model fitting. The shared loader checks missing values and applies `StandardScaler`. Each algorithm receives the same standardized feature matrix. Settings are illustrative, fixed in source code and documented there. Randomized methods use `random_state=42` where supported. Density algorithms infer cluster counts from density settings.

Run all models from the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python algorithms/run_all.py
```

Run one method directly by importing its `fit(X)` function; see `algorithms/run_all.py` for the shared experiment pipeline. The hand calculation can be run with `python algorithms/worked_example.py`.

## 5. Evaluation and results

The run records number of clusters, number of noise points, silhouette score, Davies-Bouldin index and Calinski-Harabasz score. For silhouette, higher is generally better; for Davies-Bouldin, lower is generally better; Calinski-Harabasz is generally higher for more separated and compact groups. These metrics are internal diagnostics, not proof that one clustering is objectively correct. For density methods, noise points are excluded from the three internal scores; if fewer than two non-noise clusters remain, the scores are reported as unavailable.

### Measured comparison from the included reproducible run

| Algorithm | Clusters | Noise | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|---:|
| K-Means | 3 | 0 | 0.498 | 0.756 |
| K-Medoids | 3 | 0 | 0.498 | 0.756 |
| Agglomerative | 3 | 0 | 0.492 | 0.757 |
| Divisive | 3 | 0 | 0.439 | 0.816 |
| DBSCAN | 3 | 50 | 0.579 | 0.607 |
| HDBSCAN | 2 | 15 | 0.515 | 0.607 |
| Gaussian Mixture | 3 | 0 | 0.498 | 0.756 |
| Spectral | 3 | 0 | 0.498 | 0.756 |


![Eight algorithm comparison](figures/eight_algorithm_comparison.png)

*Figure 1. PCA projection used only for visualization. Each panel shows labels produced by a different algorithm on the same standardized observations.*

![Metric heatmap](figures/algorithm_metrics_heatmap.png)

*Figure 2. Numeric comparison of internal evaluation measures. The measures have different scales; use the CSV for exact values and do not compare heatmap colors as if all columns shared a common scale.*

The algorithms need not return the same number or shape of clusters. DBSCAN and HDBSCAN may mark observations as noise; the numeric label -1 is not a regular cluster. The same data may be grouped differently because each method encodes a different definition of cluster.

## 6. Interpretation, practical relevance and limitations

For a learning-support team, cluster profiles could suggest aggregate patterns such as consistently engaged learners, moderately engaged learners or learners with lower activity indicators. These are descriptive hypotheses, not labels of ability, motivation or future performance. The CSV `results/cluster_profiles.csv` reports the average original-scale feature values for each algorithm and cluster. Use it to interpret profiles rather than guessing from cluster numbers.

Limitations: the data are synthetic; the selected features are only a small view of engagement; some algorithms require parameter choices; cluster metrics do not establish educational value; PCA can distort high-dimensional distances; and clustering is sensitive to measurement choices. Real deployment would require authorized anonymized data, consultation with educators, privacy safeguards, stability checks and careful validation.

## 7. Conclusion

Slide 17 explains that clustering methods define groups in different ways. This project demonstrates the slide's examples across centroid, hierarchical, density, model and graph-based families. Comparing all eight methods on the same prepared dataset shows why algorithm choice should follow the expected data structure and analytical question. No method is universally best; cluster quality and usefulness must be assessed in context.

## 8. References

1. Wollo University, Kombolcha Institute of Technology, Informatics College, Department of Software Engineering. *Fundamentals of Machine Learning, Chapter Four: Clustering* (course slides supplied with the assignment), Slide 17, “Common clustering algorithm families,” and Slide 18, “How do we choose a clustering method?”
2. MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
3. Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
4. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of KDD*, 226–231.
5. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD*, 160–172.
6. scikit-learn developers. *Clustering user guide*. https://scikit-learn.org/stable/modules/clustering.html
7. scikit-learn developers. *HDBSCAN API documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html

## 9. Repository structure

```text
Clustering-Assignment/
├── algorithms/       # Eight algorithm modules, shared utilities and runner
├── data/              # Simulated student-engagement CSV
├── results/           # Per-method assignments, metrics and profiles
├── figures/           # Generated comparison charts
├── Assignment_Report.pdf
├── README.md
├── FILE_GUIDE.md
├── requirements.txt
└── .gitignore
```

See `FILE_GUIDE.md` for the purpose of each file.
