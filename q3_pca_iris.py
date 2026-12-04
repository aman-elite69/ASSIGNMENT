"""Q3: PCA on the Iris dataset (4 features -> 2)."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
iris = load_iris()
X, y = iris.data, iris.target
print("Features:", iris.feature_names)

# 2. Standardize
X_scaled = StandardScaler().fit_transform(X)

# 3. PCA: 4 -> 2
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("Original shape:", X.shape, "-> Reduced shape:", X_pca.shape)

# 4. Explained variance
print("Explained variance ratio:", pca.explained_variance_ratio_.round(4))
print("Total variance retained: {:.2f}%".format(100 * pca.explained_variance_ratio_.sum()))

# 5. Scatter plot
plt.figure(figsize=(8, 6))
for i, name in enumerate(iris.target_names):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=name)
plt.xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
plt.ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
plt.title("PCA of Iris Dataset")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("outputs/q3_pca_scatter.png", dpi=150)
plt.show()

# 6. Analysis
print("""
Analysis:
- Two components keep about 95.8% of the information, so we drop 4 features to 2 with little loss.
- PC1 alone holds about 73% of the variance, PC2 about 23%.
- Setosa is clearly separated; versicolor and virginica overlap a little.
- Standardizing first is needed so no feature dominates just because of its scale.
- Benefits: easier visualization, less noise, faster models.
""")
