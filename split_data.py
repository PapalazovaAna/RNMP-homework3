import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/diabetes_binary_health_indicators_BRFSS2015.csv")

X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

X_off, X_on, y_off, y_on = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

offline = X_off.copy()
offline["Diabetes_binary"] = y_off

online = X_on.copy()
online["Diabetes_binary"] = y_on

offline.to_csv("data/offline.csv", index=False)
online.to_csv("data/online.csv", index=False)
