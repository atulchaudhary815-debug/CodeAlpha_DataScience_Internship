# CodeAlpha — Data Science Internship Projects

This repository contains four beginner-friendly projects based on the task sheet supplied for the CodeAlpha Data Science internship.

## Projects
1. **Iris Flower Classification** — classify Iris species using Scikit-learn.
2. **Unemployment Analysis with Python** — clean, explore and visualize unemployment trends, including the COVID-19 period.
3. **Car Price Prediction** — build a regression model using car features.
4. **Sales Prediction using Python** — predict sales from advertising spend and related variables.

## Setup
Use Python 3.10+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Run a project from the repository root:

```bash
python Task1_Iris_Classification/main.py
python Task2_Unemployment_Analysis/main.py
python Task3_Car_Price_Prediction/main.py
python Task4_Sales_Prediction/main.py
```

Each project saves charts and/or model outputs in its own `outputs/` folder.

## Dataset note — important
The supplied CodeAlpha PDF says to download datasets using the **“here”** links, but the extracted copy of the PDF does not expose the actual target URLs. Therefore:
- Task 1 uses Scikit-learn's built-in Iris dataset and runs without a separate download.
- Tasks 2–4 include clearly labelled **synthetic demonstration CSV files** so the code runs immediately.
- Replace those demo CSVs with the official datasets from the links in your original PDF before making final internship submissions. Check the column names and update the `COLUMN_MAP` section near the top of each script if the official dataset uses different names.
- Do not present synthetic demo data as real-world findings.

## GitHub submission
The task sheet asks for repositories named `CodeAlpha_ProjectName`, complete source code, and a LinkedIn video explanation with the GitHub link. You can either upload this whole folder as one repository or create one repository per task using the corresponding task folder plus `requirements.txt` and a README.

Suggested separate repository names:
- `CodeAlpha_IrisFlowerClassification`
- `CodeAlpha_UnemploymentAnalysis`
- `CodeAlpha_CarPricePrediction`
- `CodeAlpha_SalesPrediction`

## Internship completion reminder
The supplied task sheet says a minimum of **two or three tasks** must be completed for certificate eligibility and that one task alone is incomplete. Confirm the exact required count and submission deadline with your CodeAlpha coordinator / WhatsApp group.
