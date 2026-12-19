"""Step 2 - Data preparation.

Loads the dataset from the repository data folder, cleans it, removes
unnecessary columns, splits it into train/test sets and saves four CSVs
(Xtrain, Xtest, ytrain, ytest) to the working directory. The workflow uploads
them as an artifact for the training job.

Imputation / encoding / scaling happen inside the model Pipeline (train.py) so
they are fitted on training folds only.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("tourism_project/data/tourism.csv")
TARGET = "ProdTaken"
RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)
print(f"Loaded {DATA_PATH}: {df.shape}")

# --- cleaning -------------------------------------------------------------
# unnecessary columns: exported row index and the customer identifier
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")] + ["CustomerID"])
df = df.drop_duplicates()
# inconsistent category label ("Fe Male" is a typo for "Female")
df["Gender"] = df["Gender"].str.strip().replace({"Fe Male": "Female"})
for col in df.select_dtypes(exclude="number").columns:
    df[col] = df[col].str.strip()
print(f"After cleaning: {df.shape}  | missing values: {int(df.isna().sum().sum())}")

# --- split ----------------------------------------------------------------
X, y = df.drop(columns=[TARGET]), df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)
print(f"Xtrain {Xtrain.shape} | Xtest {Xtest.shape} | purchase rate train {ytrain.mean():.3f} / test {ytest.mean():.3f}")
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
