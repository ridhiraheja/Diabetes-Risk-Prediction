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