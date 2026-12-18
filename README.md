# DiabetesGuard AI
### Explainable Machine Learning for Diabetes Risk Prediction and Analysis

DiabetesGuard AI is an interactive machine learning project that explores diabetes-related health indicators, predicts diabetes risk, and presents model insights through an analytical dashboard.

The project brings together data science, predictive modelling, feature engineering, explainable AI, and interactive visualisation in one application.

---

## Project Overview

The primary goal of DiabetesGuard AI is to develop a data-driven system that can:

- Analyse health indicators associated with diabetes.
- Identify patterns and relationships in patient data.
- Engineer meaningful features for predictive modelling.
- Train and compare multiple classification algorithms.
- Evaluate model performance using appropriate metrics.
- Generate individual risk predictions.
- Present insights through an interactive Streamlit dashboard.

## Dataset

The project uses the Pima Indians Diabetes Dataset.

| Attribute | Details |
|:--|:--|
| Records | 768 |
| Original input features | 8 |
| Target variable | Outcome |
| Problem type | Binary Classification |

### Features Used

| Feature | Description |
|:--|:--|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin fold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Diabetes outcome (0 or 1) |

Dataset source: [Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)

## Data Science Workflow

The project follows a structured machine learning pipeline:

1. Data collection and exploration
2. Data cleaning and preprocessing
3. Missing-value treatment
4. Exploratory Data Analysis (EDA)
5. Feature engineering
6. Model development and comparison
7. Hyperparameter tuning
8. Model evaluation
9. Explainability and risk analysis
10. Interactive dashboard development

## Feature Engineering

Additional features are created to capture useful patterns beyond the original dataset:

- BMI Category
- Age Group
- Glucose Category
- Pregnancy Indicator
- BMI-Age Interaction
- Pedigree Group

## Machine Learning Models

Eight classification algorithms are implemented and compared:

| Algorithm | Approach |
|:--|:--|
| Logistic Regression | Linear classification |
| K-Nearest Neighbors | Distance-based classification |
| Gaussian Naive Bayes | Probabilistic classification |
| Decision Tree | Tree-based classification |
| Support Vector Machine | Margin-based classification |
| Random Forest | Ensemble learning |
| Gradient Boosting | Boosting-based ensemble |
| Multi-Layer Perceptron | Neural network classification |

Hyperparameter optimisation is performed using RandomizedSearchCV with cross-validation.

### Evaluation Metrics

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Specificity

## Interactive Dashboard

DiabetesGuard AI includes a Streamlit dashboard designed to make model analysis and predictions accessible through an interactive interface.

### Key Features

| Module | Functionality |
|:--|:--|
| Overview | Project summary and key dataset insights |
| Exploratory Data Analysis | Interactive statistical visualisations |
| Risk Factor Intelligence | Analysis of diabetes-related attributes |
| Model Performance | Algorithm comparison and evaluation |
| AI Risk Prediction | Individual prediction interface |
| What-if Simulator | Explore changes in input attributes |
| Explainable AI | Understand model-driven prediction factors |
| Data Quality Monitor | Inspect dataset quality |
| Prediction History | Track and review previous predictions |
| Project Information | Methodology, dataset, and project details |

## Technology Stack

| Category | Technologies |
|:--|:--|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Database | SQLite (if enabled in the application) |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git and GitHub |

## Repository Structure

```text
Diabetes-Risk-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── pima_diabetes.csv
│   ├── pima_diabetes_cleaned.csv
│   └── pima_diabetes_feature_engineered.csv
│
├── notebooks/
│   ├── 01_Dataset_Exploration.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   └── 04_Model_Training.ipynb
│
├── models/
│   └── diabetes_logistic_regression.pkl
│
└── results/
    ├── diabetes_predictions.csv
    └── final_model_metrics.csv
```

The structure is illustrative; actual files and additional modules may vary.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/ridhiraheja/Diabetes-Risk-Prediction.git
cd Diabetes-Risk-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Dashboard

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Interpretation and Limitations

The project explores relationships between health indicators and predicted diabetes outcomes. Model explanations and feature importance are intended to support understanding of the model, not establish medical causation.

The Pima Indians Diabetes Dataset represents a specific population and may not generalise to all individuals.

DiabetesGuard AI is an academic machine learning project, not a clinically validated diagnostic system. Its predictions should not replace professional medical advice.

## Future Scope

- Experiment with additional datasets and more diverse populations.
- Explore advanced ensemble and deep learning approaches.
- Integrate SHAP-based explanations.
- Improve model generalisation and validation.
- Expand prediction analytics and reporting.
- Explore secure cloud-based prediction history storage.

## Author

**Ridhi Raheja**

B.Tech – Computer Science and Engineering  
Data Science Domain


*DiabetesGuard AI — Turning health data into interpretable machine learning insights.*

## Human oversight and threshold simulator

- **Human Oversight:** review queue with filters, per-record review (status, assessment, flagged factors, notes), timeline, feedback analytics and audit trail.
- **Threshold Simulator:** metrics and confusion matrix from `results/diabetes_predictions.csv`. It does not change the model.
- **Explainability:** per-record contributions are Logistic Regression coefficient x transformed input, using the currently loaded model.
- **Database** (`results/prediction_history.db`): `predictions` (unchanged), `prediction_reviews` (one current review per prediction) and `audit_log`, filled by SQLite triggers. Earlier note text is not versioned.
- **Run:** `pip install -r requirements.txt`, then `streamlit run app.py`.
- **Limitations:** no sign-in, so reviewer names are unverified; reviewer agreement is not accuracy; this is not a clinical tool.

## Intelligence, governance and record tools
- **AI Intelligence:** counterfactuals (Glucose, BMI, Blood pressure only, within 5th-95th percentile and safety floors), uncertainty monitor, interaction explorer.
- **Records & Reports:** search, comparison, alerts and PDF reports. Batch rows are reviewed on the Human Oversight page.
- **New tables:** `model_versions`, `prediction_versions`. Predictions made earlier show "Not recorded".
- **Architecture:** `app.py` (UI and prediction), `oversight.py` (reviews and audit), `insights.py` (the rest).
- **Screenshots:** _add here_

## Setup (Windows PowerShell, Python 3.12+)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
## Project structure
`app.py`, `oversight.py`, `insights.py`, `data/`, `models/`, `results/` (includes `prediction_history.db`), `notebooks/`.

## Database design
| Table | Holds |
|---|---|
| predictions | one row per prediction |
| prediction_reviews | current review, keyed by prediction ID |
| audit_log | prediction, review, report and deletion events |
| model_versions | model file hash and notes |
| prediction_versions | model used by each prediction |

Links use prediction IDs and triggers; foreign keys are not enforced.

## Human review workflow
Predict, open Human Oversight, choose a record, set status and assessment, save. The model output is never changed.

## Further limitations
- Input checks warn but do not block.
- Age is the only subgroup analysed.
- Calibration has not been evaluated.
- Evaluation metrics are read from the results file, not stored per model version.

## Explainability, governance and limits
- **Contributing factors:** coefficient x transformed input of the loaded Logistic Regression. Not causal.
- **Counterfactuals:** a grid search over Glucose, BMI and Blood pressure (5th-95th percentile, safety floors) using the real model. Mathematical scenarios only.
- **Uncertainty:** distance from the threshold. Calibration is not evaluated, so probabilities are not certainty.
- **Drift:** PSI (below 0.1 low, 0.1-0.25 moderate, above 0.25 significant) against the dataset. It does not show worse performance.
- **Subgroups:** age, pregnancies and BMI bands on the rebuilt held-out split; groups with under 20 cases in a class are flagged.
- **Schema version:** `PRAGMA user_version` is 2.
- **Architecture:** the Streamlit UI calls helpers in `oversight.py` and `insights.py`, which read and write one SQLite file.

## Screenshots
Add screenshots of each page here.

## All limitations
Academic project, not a medical device. Small dataset (Pima Indians, women 21+). No sign-in, so reviewer names are unverified. Input checks warn only. Foreign keys are not enforced. Model training date is not stored.
