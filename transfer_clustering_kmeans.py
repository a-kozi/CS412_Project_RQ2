import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# load original aggregated data
df = pd.read_csv("data/team_transfer_features.csv")
features = ["incoming_transfers", "outgoing_transfers", "avg_transfer_rating"]

# handle missing ratings using median
df_imputed = df.copy()
df_imputed[features] = df_imputed[features].fillna(df_imputed[features].median())
df_imputed.to_csv("data/team_transfer_imputed.csv", index=False)
print("Save data/team_transfer_imputed.csv")

# standardize features
scaler = StandardScaler()
df_scaled = df_imputed.copy()
df_scaled[features] = scaler.fit_transform(df_imputed[features])
df_scaled.to_csv("data/team_transfer_scaled.csv", index=False)
print("Save data/team_transfer_scaled.csv")

X_scaled = df_scaled[features].to_numpy()

# testing different numbers of clusters for teams recruiting plans
scores = {}
for k in range(2, 7):
    model = KMeans(n_clusters=k, random_state=50, n_init=10)
    labels = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    scores[k] = score

# save silhouette scores as CSV
silhouette_df = pd.DataFrame({"k": list(scores.keys()), "silhouette_score": list(scores.values())})
silhouette_df.to_csv("data/kmeans_silhouette_scores.csv", index=False)
print("Save data/kmeans_silhouette_scores.csv")

# plot silhouette scores
plt.figure(figsize=(8, 5))
plt.plot(list(scores.keys()), list(scores.values()), marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-means Cluster Selection")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/kmeans_silhouette.png", dpi=300)
plt.close()

# choose K with highest silhouette score
best_k = max(scores, key=scores.get)
print(f"\nBest K: {best_k}")
print(f"Silhouette Score: {scores[best_k]:.3f}")

# fit final K-means
kmeans = KMeans(n_clusters=best_k, random_state=50, n_init=10)

# create a new dataframe for cluster assignments
df_clustered = df_imputed.copy()
df_clustered["cluster"] = kmeans.fit_predict(X_scaled)
df_clustered.to_csv("data/team_transfer_clusters.csv", index=False)
print("Save data/team_transfer_clusters.csv")

# add cluster averages in new csv
cluster_summary = (df_clustered.groupby("cluster")[features].mean().round(3))
cluster_summary["team_count"] = (df_clustered.groupby("cluster").size())
cluster_summary.to_csv("data/cluster_summary.csv")
print("\nCluster Summary:")
print(cluster_summary)
print("Save data/cluster_summary.csv")

# PCA visualization (2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df_pca = df_clustered.copy()
df_pca["PC1"] = X_pca[:, 0]
df_pca["PC2"] = X_pca[:, 1]
df_pca.to_csv("data/team_transfer_pca.csv", index=False)
print("Save data/team_transfer_pca.csv")

# plot PCA clusters
plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df_clustered["cluster"],
    cmap="tab10",
    alpha=0.7
)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Team Transfer Strategy Clusters (PCA)")
plt.colorbar(scatter, label="Cluster")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/team_transfer_clusters.png", dpi=300)
plt.show()
