"""Q4: Find-S algorithm using training examples from a CSV file."""
import pandas as pd

# 2. Read CSV
data = pd.read_csv("findS_data.csv")
print("Training examples:\n", data, "\n")

attributes = data.iloc[:, :-1].values
target = data.iloc[:, -1].values

# 3. Initialize most specific hypothesis
hypothesis = ["0"] * attributes.shape[1]
print("Initial hypothesis:", hypothesis, "\n")

# 4 & 5. Apply Find-S, show hypothesis after each example
for i, (row, label) in enumerate(zip(attributes, target), start=1):
    if str(label).strip().lower() == "yes":
        for j, value in enumerate(row):
            if hypothesis[j] == "0":
                hypothesis[j] = value
            elif hypothesis[j] != value:
                hypothesis[j] = "?"
    print(f"After example {i} ({label}): {hypothesis}")

# 6. Final hypothesis
print("\nFinal hypothesis:", hypothesis)
