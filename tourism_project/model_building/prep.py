import pandas as pd
from sklearn.model_selection import train_test_split

#dropping column unnamed and Customer ID
df.drop(columns=['Unnamed: 0'], inplace=True)

df.drop(columns=['CustomerID'], inplace=True)

# Let's check the unique values in Gender column
print("Before correction:", df['Gender'].unique())

# Standardize the 'Gender' category spelling (e.g. mapping 'Fe Male' to 'Female')
df['Gender'] = df['Gender'].replace('Fe Male', 'Female')

# Verify the correction
print("After correction:", df['Gender'].unique())
# Inspect unique values in the MaritalStatus column
print("Before correction:", df['MaritalStatus'].unique())

# Standardize MaritalStatus (e.g. standardizing 'Single' and 'Unmarried' if required, or fixing typos)
# For instance, 'Single' and 'Unmarried' are often recorded separately; let's see if we should combine them or fix any specific spelling.
# df_tm['MaritalStatus'] = df_tm['MaritalStatus'].replace('Unmarried', 'Single')

# Let's display the frequency counts of each category
print("\nCategory counts:")
print(df['MaritalStatus'].value_counts())
# Standardize 'Unmarried' to 'Single' in MaritalStatus column
df['MaritalStatus'] = df['MaritalStatus'].replace('Unmarried', 'Single')

# Verify the updated category distribution
print("After correction unique values:", df['MaritalStatus'].unique())
print("\nUpdated Category Counts:")
print(df['MaritalStatus'].value_counts())

# Drop non-predictive columns (CustomerID) and the target variable (ProdTaken) to define features X
X = df.drop(columns=['CustomerID', 'ProdTaken'])
y = df['ProdTaken']

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# stratify=y keeps the (imbalanced) failure ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("Type values kept as:", sorted(X["Type"].unique()))
