"""Q5: KNN classification on random 1-D data for several values of K."""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# 1. Generate 100 random values in [0, 1]
x = np.random.rand(100)

# 2. First 50 = training, remaining 50 = test
x_train, x_test = x[:50], x[50:]

# 3. Labels for training data: x <= 0.5 -> Class 1, else Class 2
y_train = np.where(x_train <= 0.5, 1, 2)
y_true_test = np.where(x_test <= 0.5, 1, 2)  # only used to check accuracy


def knn_predict(x_train, y_train, x_query, k):
    preds = []
    for q in x_query:
        dist = np.abs(x_train - q)
        nearest = np.argsort(dist)[:k]
        votes = np.bincount(y_train[nearest], minlength=3)
        preds.append(np.argmax(votes))  # ties go to the lower class number
    return np.array(preds)


# 5 & 6. Classify test data for each K
k_values = [1, 2, 3, 4, 5, 20, 30]
results = {}
for k in k_values:
    results[k] = knn_predict(x_train, y_train, x_test, k)
    print(f"\nK = {k}")
    for i, (xi, p) in enumerate(zip(x_test, results[k]), start=51):
        print(f"  x{i} = {xi:.4f} -> Class {p}")

# 7. Compare results
print("\nComparison across K:")
print(f"{'K':<4}{'Class 1':>9}{'Class 2':>9}{'Accuracy vs rule':>20}")
for k in k_values:
    p = results[k]
    acc = 100 * np.mean(p == y_true_test)
    print(f"{k:<4}{np.sum(p == 1):>9}{np.sum(p == 2):>9}{acc:>19.1f}%")

# 8. Visualization
fig, axes = plt.subplots(len(k_values), 1, figsize=(10, 14), sharex=True)
for ax, k in zip(axes, k_values):
    ax.scatter(x_train, np.zeros(50), c=np.where(y_train == 1, "blue", "red"),
               marker="o", s=40, label="Train")
    ax.scatter(x_test, np.full(50, 0.3), c=np.where(results[k] == 1, "blue", "red"),
               marker="x", s=40, label="Test (predicted)")
    ax.axvline(0.5, color="gray", linestyle="--")
    ax.set_yticks([])
    ax.set_title(f"K = {k}  (blue = Class 1, red = Class 2)")
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("x")
plt.tight_layout()
plt.savefig("outputs/q5_knn.png", dpi=150)
plt.show()

print("""
Observations:
- Results are almost the same for every K: accuracy is 98-100%, because the classes are cleanly split at x = 0.5.
- Only test points very close to 0.5 change class between different K values.
- K = 1 depends on a single neighbour, so it is the most sensitive to noise (fine here because labels are noise-free).
- Very large K averages over many points, which smooths the boundary but can hurt near the boundary on other data.
""")
