"""Step 1 - Data registration.

Reads tourism_project/data/tourism.csv from the repository, checks that every
expected column is present and sensible, and prints a short summary.
Exits non-zero on failure so the GitHub Actions job fails early.
"""
import sys
from pathlib import Path

import pandas as pd

DATA_PATH = Path("tourism_project/data/tourism.csv")

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
    "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
    "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation",
    "MonthlyIncome",
]


def validate(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[FAIL] dataset not found at {path}")
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"[FAIL] missing expected columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        print(f"[INFO] extra columns (will be dropped in prep): {extra}")
    if df["ProdTaken"].isna().any() or not set(df["ProdTaken"].unique()) <= {0, 1}:
        sys.exit("[FAIL] ProdTaken must be binary (0/1) with no nulls")
    return df


def summarise(df: pd.DataFrame) -> None:
    print("[OK] all expected columns are present")
    print(f"Rows x columns   : {df.shape[0]} x {df.shape[1]}")
    print(f"Purchase rate    : {df['ProdTaken'].mean():.3f}  ({df['ProdTaken'].sum()} buyers)")
    print(f"Duplicate rows   : {int(df.duplicated().sum())}")
    nulls = df.isna().sum()
    print("Missing values   : " + (nulls[nulls > 0].to_dict().__str__() if (nulls > 0).any() else "none"))
    print("\nDtypes:\n" + df.dtypes.to_string())


if __name__ == "__main__":
    summarise(validate())
