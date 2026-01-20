# ---------- TOPSIS COMMAND LINE PROGRAM ----------

import sys
import pandas as pd
import numpy as np
import os

if len(sys.argv) != 5:
    print("Usage: python topsis.py <InputDataFile> <Weights> <Impacts> <OutputResultFileName>")
    sys.exit(0)

input_file = sys.argv[1]
weights = sys.argv[2]
impacts = sys.argv[3]
output_file = sys.argv[4]

if not os.path.exists(input_file):
    print("Input file not found")
    sys.exit(0)

df = pd.read_csv(input_file)

if df.shape[1] < 3:
    print("Input file must contain three or more columns")
    sys.exit(0)

data = df.iloc[:, 1:]

if not np.all(data.applymap(np.isreal)):
    print("From 2nd to last columns must contain numeric values only")
    sys.exit(0)

weights = weights.split(",")
impacts = impacts.split(",")

if len(weights) != data.shape[1] or len(impacts) != data.shape[1]:
    print("Number of weights and impacts must match number of criteria")
    sys.exit(0)

for i in impacts:
    if i not in ['+', '-']:
        print("Impacts must be either + or -")
        sys.exit(0)

weights = np.array(weights, dtype=float)

norm = data / np.sqrt((data ** 2).sum())
weighted = norm * weights

ideal_best, ideal_worst = [], []

for i in range(data.shape[1]):
    if impacts[i] == '+':
        ideal_best.append(weighted.iloc[:, i].max())
        ideal_worst.append(weighted.iloc[:, i].min())
    else:
        ideal_best.append(weighted.iloc[:, i].min())
        ideal_worst.append(weighted.iloc[:, i].max())

ideal_best = np.array(ideal_best)
ideal_worst = np.array(ideal_worst)

d_pos = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
d_neg = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

score = d_neg / (d_pos + d_neg)

df["Topsis Score"] = score
df["Rank"] = df["Topsis Score"].rank(ascending=False).astype(int)

df.to_csv(output_file, index=False)

print("TOPSIS analysis completed successfully!")
