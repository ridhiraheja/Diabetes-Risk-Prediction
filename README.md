\# DiabetesGuard AI

\### An Explainable Machine Learning-Based Diabetes Risk Prediction and Analysis System



DiabetesGuard AI is a machine learning-based project designed to analyse health-related attributes and estimate the likelihood of diabetes using classification algorithms.



The project combines data preprocessing, exploratory data analysis, feature engineering, machine learning model comparison, explainable AI, and an interactive Streamlit dashboard.



\## Project Objectives



\- Analyse factors associated with diabetes.

\- Perform data cleaning and preprocessing.

\- Explore relationships between health attributes and diabetes outcomes.

\- Engineer meaningful features to improve predictive modelling.

\- Train and compare multiple machine learning classification algorithms.

\- Evaluate models using appropriate performance metrics.

\- Provide interpretable prediction insights.

\- Build an interactive dashboard for diabetes risk analysis and prediction.



\## Dataset



The project uses the \*\*Pima Indians Diabetes Dataset\*\*.



Dataset characteristics:

\- 768 observations.

\- 8 original input features.

\- 1 target variable: Outcome.



\### Original Features



| Feature | Description |

|---|---|

| Pregnancies | Number of pregnancies |

| Glucose | Plasma glucose concentration |

| BloodPressure | Diastolic blood pressure |

| SkinThickness | Triceps skin fold thickness |

| Insulin | 2-hour serum insulin |

| BMI | Body Mass Index |

| DiabetesPedigreeFunction | Diabetes pedigree function |

| Age | Age in years |

| Outcome | Diabetes outcome (0 or 1) |



Dataset source: \[Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)



\## Machine Learning Algorithms



The project explores and compares the following classification algorithms:



1\. Logistic Regression

2\. K-Nearest Neighbors

3\. Gaussian Naive Bayes

4\. Decision Tree

5\. Support Vector Machine

6\. Random Forest

7\. Gradient Boosting

8\. Multi-Layer Perceptron Neural Network



Hyperparameter tuning is performed using RandomizedSearchCV.



Model evaluation includes:

\- Accuracy

\- Precision

\- Recall

\- F1-score

\- ROC-AUC

\- Confusion Matrix

\- Specificity



\## Feature Engineering



Additional features are developed to capture useful patterns, including:



\- BMI Category

\- Age Group

\- Glucose Category

\- Pregnancy Indicator

\- BMI-Age Interaction

\- Pedigree Group



\## Dashboard Features



The Streamlit dashboard is designed to provide:



\- Interactive project overview.

\- Exploratory data analysis.

\- Risk factor analysis.

\- Model performance comparison.

\- Individual diabetes risk prediction.

\- What-if simulation.

\- Explainable AI insights.

\- Data quality monitoring.

\- Prediction history with persistent storage.

\- Interactive charts, tables, and downloadable outputs.



\## Project Structure



```text

DiabetesGuard-AI/

│

├── app.py

├── data/

│   ├── pima\_diabetes.csv

│   ├── pima\_diabetes\_cleaned.csv

│   ├── pima\_diabetes\_feature\_engineered.csv

│   └── feature\_correlation.csv

│

├── notebooks/

│   ├── 01\_Dataset\_Exploration.ipynb

│   ├── 02\_Data\_Preprocessing.ipynb

│   ├── 03\_Feature\_Engineering.ipynb

│   └── 04\_Model\_Training.ipynb

│

├── models/

│   └── diabetes\_logistic\_regression.pkl

│

├── results/

│   ├── diabetes\_predictions.csv

│   └── final\_model\_metrics.csv

│

├── .gitignore

└── README.md

```



\*Note: The structure above describes the intended organisation. Actual filenames and folders may vary.\*



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/ridhiraheja/Diabetes-Risk-Prediction.git

cd Diabetes-Risk-Prediction

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```bash

.venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

pip install pandas numpy scikit-learn matplotlib seaborn plotly streamlit joblib

```



Install any additional libraries required by the application.



\### 4. Run the dashboard



```bash

streamlit run app.py

```



\## Limitations



This project is intended for academic and educational purposes. It is not a clinically validated diagnostic tool and should not replace professional medical assessment.



The dataset represents a specific population, so model performance and predictions may not generalise to all individuals.



\## Future Improvements



\- Explore additional datasets for improved generalisability.

\- Experiment with advanced ensemble learning techniques.

\- Improve explainability using SHAP.

\- Add more robust model validation.

\- Extend prediction analytics and reporting features.



\## Author



\*\*Ridhi Raheja\*\*



B.Tech – Computer Science and Engineering  

Data Science Domain



GitHub: \[ridhiraheja](https://github.com/ridhiraheja)



\---



\*DiabetesGuard AI – Making diabetes risk analysis more interactive and interpretable through machine learning.\*

