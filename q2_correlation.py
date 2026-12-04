"""Q2: Correlation analysis and pair plot on the California Housing dataset."""
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# 1. Load dataset
df = fetch_california_housing(as_frame=True).frame

# 2. Correlation matrix
corr = df.corr(numeric_only=True)
print("Correlation matrix:\n", corr.round(2), "\n")

# 3. Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/q2_heatmap.png", dpi=150)
plt.show()

# 4. Strong correlations (|r| >= 0.5, each pair once)
print("Strong correlations (|r| >= 0.5):")
cols = corr.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r = corr.iloc[i, j]
        if abs(r) >= 0.5:
            kind = "positive" if r > 0 else "negative"
            print(f"  {cols[i]} vs {cols[j]}: {r:.2f} ({kind})")

# 5. Pair plot (sample of 1000 rows so it runs fast)
selected = ["MedInc", "HouseAge", "AveRooms", "Latitude", "MedHouseVal"]
sns.pairplot(df[selected].sample(1000, random_state=42), corner=True, plot_kws={"s": 10, "alpha": 0.6})
plt.savefig("outputs/q2_pairplot.png", dpi=150)
plt.show()

# 6. Observations
print("""
Observations:
- MedInc has the strongest positive link with MedHouseVal (about 0.69): richer areas, costlier houses.
- AveRooms and AveBedrms are positively correlated (more rooms usually means more bedrooms).
- Latitude and Longitude are strongly negatively correlated (about -0.92) because of California's diagonal shape.
- Latitude has a weak negative link with MedHouseVal (southern areas tend to be pricier).
- HouseAge, Population and AveOccup have weak correlation with price.
- Correlation shows linear links only, and it does not prove cause and effect.
""")
