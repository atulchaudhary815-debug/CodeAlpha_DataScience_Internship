"""Car Price Prediction — CodeAlpha Task 3.
Replace the demo CSV with the official dataset before final submission.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "car_price_demo.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Change these names to match the official dataset.
TARGET = "Selling_Price"
FEATURES = ["Brand", "Year", "Kilometers_Driven", "Horsepower", "Fuel_Type"]

df = pd.read_csv(DATA)
missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns {missing}. Update FEATURES/TARGET in main.py.")
df = df[FEATURES + [TARGET]].copy()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])
df = df[df[TARGET] > 0]
if len(df) < 10:
    raise ValueError("Not enough valid rows to train. Check your dataset.")

X, y = df[FEATURES], df[TARGET]
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = [c for c in FEATURES if c not in numeric]

numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                             ("onehot", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer([("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)])
model = Pipeline([("preprocess", preprocessor),
                  ("regressor", RandomForestRegressor(n_estimators=300, random_state=42, min_samples_leaf=2))])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred)
print(f"MAE:  {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R²:   {r2:.3f}")

plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=pred)
low, high = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
plt.plot([low, high], [low, high], linestyle="--")
plt.xlabel("Actual selling price")
plt.ylabel("Predicted selling price")
plt.title("Actual vs Predicted Car Prices")
plt.tight_layout()
plt.savefig(OUT / "actual_vs_predicted.png", dpi=150)
plt.close()

pd.DataFrame({"Actual_Price": y_test, "Predicted_Price": pred}).to_csv(OUT / "predictions.csv", index=False)
print(f"Outputs saved to: {OUT}")
print("Reminder: demo data is synthetic; use the official dataset for internship results.")
