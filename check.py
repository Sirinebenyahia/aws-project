import pandas as pd, xgboost, sklearn

cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
train = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=cols)
test  = pd.read_csv("data/test_FD001.txt",  sep=r"\s+", header=None, names=cols)

print("Train :", train.shape, "| moteurs :", train["unit"].nunique())
print("Test  :", test.shape,  "| moteurs :", test["unit"].nunique())
print(train.head(3))
print("Tout est prêt ✅")