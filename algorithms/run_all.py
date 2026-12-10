"""Run all eight clustering examples and create comparable result files."""
from pathlib import Path
import sys, json
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from common import load_data, FEATURES, RESULTS, evaluate, save_assignments
import kmeans,kmedoids,agglomerative,divisive,dbscan,hdbscan,gaussian_mixture,spectral

def main():
    df,X,scaler=load_data(); methods={
      "K-Means":lambda:kmeans.fit(X),"K-Medoids":lambda:kmedoids.fit(X),
      "Agglomerative":lambda:agglomerative.fit(X),"Divisive":lambda:divisive.fit(X),
      "DBSCAN":lambda:dbscan.fit(X),"HDBSCAN":lambda:hdbscan.fit(X),
      "Gaussian Mixture":lambda:gaussian_mixture.fit(X),"Spectral":lambda:spectral.fit(X)}
    summaries=[]; labels_by_name={}
    for name,fn in methods.items():
        labels,model=fn(); labels_by_name[name]=labels; save_assignments(df,labels,name.lower().replace(" ","_"))
        metrics=evaluate(X,labels); metrics.update({"algorithm":name,"observations":len(df)})
        summaries.append(metrics); print(f"{name:20s} clusters={metrics['n_clusters']} noise={metrics['noise_points']} silhouette={metrics['silhouette']:.3f}")
    pd.DataFrame(summaries).to_csv(RESULTS/"algorithm_comparison.csv",index=False)
    # Profile means for algorithms with assigned clusters; noise is retained as -1.
    profiles=[]
    for name,labels in labels_by_name.items():
        for lab in sorted(set(labels)):
            subset=df.loc[np.asarray(labels)==lab,FEATURES]
            row={"algorithm":name,"cluster":int(lab),"size":len(subset)}
            row.update(subset.mean().to_dict()); profiles.append(row)
    pd.DataFrame(profiles).to_csv(RESULTS/"cluster_profiles.csv",index=False)
    # Combined PCA visualization: one panel per algorithm.
    coords=PCA(n_components=2,random_state=42).fit_transform(X)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(17,8),constrained_layout=True)
    for ax,(name,labels) in zip(axes.flat,labels_by_name.items()):
        sc=ax.scatter(coords[:,0],coords[:,1],c=labels,cmap="tab10",s=23,alpha=.82,edgecolors="none")
        ax.set_title(name,fontsize=11,fontweight="bold"); ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.grid(alpha=.2)
    fig.suptitle("Eight clustering methods on the same standardized student-engagement data",fontsize=14)
    fig.savefig(RESULTS.parent/"figures"/"eight_algorithm_comparison.png",dpi=180); plt.close(fig)
    # Feature distribution/profile heatmap (algorithm-level metric comparison).
    comp=pd.DataFrame(summaries).set_index("algorithm")[["n_clusters","noise_points","silhouette","davies_bouldin"]]
    fig,ax=plt.subplots(figsize=(10,5)); im=ax.imshow(comp.fillna(0).values,aspect="auto",cmap="YlGnBu")
    ax.set_xticks(range(len(comp.columns)),comp.columns,rotation=20,ha="right"); ax.set_yticks(range(len(comp.index)),comp.index)
    for i in range(len(comp.index)):
      for j in range(len(comp.columns)):
        v=comp.iloc[i,j]; ax.text(j,i,"n/a" if pd.isna(v) else f"{v:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(im,ax=ax,label="Metric value (visual aid; metrics have different scales)"); ax.set_title("Algorithm comparison metrics")
    fig.tight_layout(); fig.savefig(RESULTS.parent/"figures"/"algorithm_metrics_heatmap.png",dpi=180); plt.close(fig)
    (RESULTS/"run_summary.json").write_text(json.dumps({"dataset":"synthetic student engagement practice data","n_observations":len(df),"features":FEATURES,"random_state":42,"algorithms":8},indent=2))
    print("\nSaved assignments, profiles, metrics and figures.")
if __name__=="__main__": main()
