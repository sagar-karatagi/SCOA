import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances_argmin
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

class Particle:
    def __init__(self, dim, bounds):
        self.position = np.random.uniform(bounds[0], bounds[1], dim)
        self.velocity = np.zeros(dim)
        self.best_position = self.position.copy()
        self.best_score = float('inf')

def clustering_cost(position, data, k):
    centroids = position.reshape(k, -1)
    labels = pairwise_distances_argmin(data, centroids)
    diff = data - centroids[labels]
    return np.sum(diff * diff)

def pso(cost_func, dim, bounds, num_particles=10, num_iters=30, data=None, k=None):
    w, c1, c2 = 0.9, 1.5, 1.5
    swarm = [Particle(dim, bounds) for _ in range(num_particles)]
    global_best_position = None
    global_best_score = float('inf')
    best_scores = []

    for p in swarm:
        p.best_score = cost_func(p.position, data, k)
        if p.best_score < global_best_score:
            global_best_score = p.best_score
            global_best_position = p.position.copy()

    for _ in range(num_iters):
        for p in swarm:
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            p.velocity = (
                w * p.velocity
                + c1 * r1 * (p.best_position - p.position)
                + c2 * r2 * (global_best_position - p.position)
            )
            p.position += p.velocity
            p.position = np.clip(p.position, bounds[0], bounds[1])

            score = cost_func(p.position, data, k)
            if score < p.best_score:
                p.best_score = score
                p.best_position = p.position.copy()
            if score < global_best_score:
                global_best_score = score
                global_best_position = p.position.copy()

        best_scores.append(global_best_score)

    return global_best_position, best_scores


# ------------------ Load and Normalize Data ------------------

data = pd.read_csv(r"C:\Users\ichbi\OneDrive\Desktop\SCOA_A7.csv")
X = data[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].values
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

k = 3
dim = k * X.shape[1]
bounds = (0, 1)

best_position, pso_wcss = pso(clustering_cost, dim, bounds, num_particles=15, num_iters=30, data=X, k=k)
best_centroids = best_position.reshape(k, -1)
labels_pso = pairwise_distances_argmin(X, best_centroids)

# ------------------ K-Means ------------------

kmeans = KMeans(n_clusters=k, init='random', n_init=1, max_iter=30, random_state=42)
kmeans.fit(X)
labels_kmeans = kmeans.labels_

kmeans_wcss = []
temp_kmeans = KMeans(n_clusters=k, init='random', n_init=1, random_state=42)
for i in range(1, 31):
    temp_kmeans.set_params(max_iter=i)
    temp_kmeans.fit(X)
    kmeans_wcss.append(temp_kmeans.inertia_)

# ------------------ PLOTS ------------------

# 1️⃣ Convergence Plot (PSO vs K-Means)
plt.plot(pso_wcss, label='PSO WCSS')
plt.plot(kmeans_wcss, label='K-Means WCSS')
plt.xlabel("Iterations")
plt.ylabel("WCSS")
plt.title("Convergence of PSO vs K-Means")
plt.legend()
plt.show()

# 2️⃣ PSO Clustering
for i in range(k):
    plt.scatter(X[labels_pso == i, 0], X[labels_pso == i, 1], label=f"Cluster {i+1}")
plt.scatter(best_centroids[:, 0], best_centroids[:, 1], c='black', s=80, marker='X', label='Centroids')
plt.xlabel("Age")
plt.ylabel("Income")
plt.title("PSO Clustering")
plt.legend()
plt.show()

# 3️⃣ K-Means Clustering
for i in range(k):
    plt.scatter(X[labels_kmeans == i, 0], X[labels_kmeans == i, 1], label=f"Cluster {i+1}")
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='black', s=80, marker='X', label='Centroids')
plt.xlabel("Age")
plt.ylabel("Income")
plt.title("K-Means Clustering")
plt.legend()
plt.show()

# ------------------ Results ------------------
print(f"Final PSO WCSS: {pso_wcss[-1]:.4f}")
print(f"Final K-Means WCSS: {kmeans.inertia_:.4f}")
