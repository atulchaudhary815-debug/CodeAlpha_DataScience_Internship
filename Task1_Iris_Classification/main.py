"""Iris Flower Classification — CodeAlpha Task 1."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Load the built-in Iris dataset (150 samples, 4 measurements, 3 species).
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
print(f"Test accuracy: {accuracy:.3f}")
print("\nClassification report:")
print(classification_report(y_test, pred, target_names=iris.target_names))

cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted species")
plt.ylabel("Actual species")
plt.title("Iris — Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150)
plt.close()

# Save a small prediction example.
sample = X_test.iloc[[0]]
predicted_name = iris.target_names[model.predict(sample)[0]]
actual_name = iris.target_names[y_test.iloc[0]]
print(f"\nExample: actual={actual_name}, predicted={predicted_name}")
print(f"Outputs saved to: {OUT}")
