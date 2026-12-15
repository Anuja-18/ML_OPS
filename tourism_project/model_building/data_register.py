import pandas as pd

RAW_PATH = "/content/drive/My Drive/Machine Learning Course 2026/Module 9 - ML Pipeline/tourism.csv"
# Load the raw dataset
df = pd.read_csv(RAW_PATH)

expected_columns = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "Occupation",
    "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting", "Designation",
    "MonthlyIncome", "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups",
    "DurationOfPitch",
]

missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print("Failure distribution:")
print(df["Failure"].value_counts())
