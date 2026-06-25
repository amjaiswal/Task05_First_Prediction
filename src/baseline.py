import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/employee_attrition.csv")

df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

baseline_prediction = y.mode()[0]

baseline_accuracy = (y_test == baseline_prediction).mean()

print("Baseline Accuracy:", baseline_accuracy)