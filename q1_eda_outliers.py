"""Q1: EDA and outlier detection on the California Housing dataset."""
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

# 1. Load dataset
df = fetch_california_housing(as_frame=True).frame
print("Shape:", df.shape)
print(df.head(), "\n")

# 2. Numerical features
num_cols = df.select_dtypes(include="number").columns.tolist()
print("Numerical features:", num_cols, "\n")
print(df.describe().T, "\n")

# 3. Histograms
df[num_cols].hist(bins=40, figsize=(14, 10), edgecolor="black")
plt.suptitle("Histograms of Numerical Features")
plt.tight_layout()
plt.savefig("outputs/q1_histograms.png", dpi=150)
plt.show()

# 4. Box plots
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, col in zip(axes.ravel(), num_cols):
    ax.boxplot(df[col], vert=False)
    ax.set_title(col)
plt.suptitle("Box Plots of Numerical Features")
plt.tight_layout()
plt.savefig("outputs/q1_boxplots.png", dpi=150)
plt.show()

# 5. Outliers using the IQR rule
print("Outlier analysis (IQR rule: below Q1-1.5*IQR or above Q3+1.5*IQR)")
print(f"{'Feature':<12}{'Lower':>12}{'Upper':>12}{'Outliers':>10}{'%':>8}{'Skew':>8}")
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = ((df[col] < low) | (df[col] > high)).sum()
    print(f"{col:<12}{low:>12.2f}{high:>12.2f}{n:>10}{100*n/len(df):>8.2f}{df[col].skew():>8.2f}")

# 6. Observations
print("""
Observations:
- MedInc, AveRooms, AveBedrms, Population and AveOccup are right-skewed (long tail to the right).
- AveRooms, AveBedrms, AveOccup have extreme outliers (e.g. very large averages), likely
  vacation homes, hotels or data errors in sparsely populated blocks.
- Population and MedInc also have many high-end outliers.
- HouseAge is fairly spread out, with a spike at 52 (values are capped).
- MedHouseVal (target) has a spike at 5.0 because prices are capped at $500,000.
- Latitude and Longitude are bimodal (two clusters: Bay Area and Los Angeles) and have no real outliers.
""")
