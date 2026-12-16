import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset from the project's local directory path
df = pd.read_csv("tourism_project/data/tourism.csv")

# Drop non-predictive columns (CustomerID) and the target variable (ProdTaken) to define features X
X = df.drop(columns=['CustomerID', 'ProdTaken'], errors='ignore')
y = df['ProdTaken']

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# stratify=y keeps the (imbalanced) ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
yytrain = pd.DataFrame(ytrain)
yytest = pd.DataFrame(ytest)
yytrain.to_csv("ytrain.csv", index=False)
yytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
