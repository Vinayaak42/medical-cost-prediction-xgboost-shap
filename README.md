# 🏥 Medical Cost Prediction
### End-to-End Machine Learning Regression + Explainable AI + Streamlit

> A complete machine learning project that predicts estimated medical insurance charges from patient information and explains individual predictions using SHAP Explainable AI. The trained model is integrated into an interactive Streamlit application.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Key Features](#-key-features)
- [Dataset](#-dataset)
- [Features](#-features)
- [Target Variable](#-target-variable)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Preprocessing](#-data-preprocessing)
- [Machine Learning Models](#-machine-learning-models)
- [Model Evaluation](#-model-evaluation)
- [Cross-Validation and Hyperparameter Tuning](#-cross-validation-and-hyperparameter-tuning)
- [Final Model](#-final-model)
- [Explainable AI with SHAP](#-explainable-ai-with-shap)
- [Streamlit Application](#-streamlit-application)
- [Application Workflow](#-application-workflow)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Installation](#-installation)
- [Running the Project](#-running-the-project)
- [Using the Streamlit App](#-using-the-streamlit-app)
- [Model Files](#-model-files)
- [Notebook Guide](#-notebook-guide)
- [Example Prediction](#-example-prediction)
- [Screenshots](#-screenshots)
- [Results](#-results)
- [Important Implementation Notes](#-important-implementation-notes)
- [Troubleshooting](#-troubleshooting)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Learning Outcomes](#-learning-outcomes)
- [Disclaimer](#-disclaimer)
- [Author](#-author)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)

---

## 📖 Project Overview

Medical insurance costs can vary substantially between individuals. Factors such as age, body mass index, smoking status, number of children, sex, and residential region can contribute to differences in estimated insurance charges.

This project builds an end-to-end regression machine learning system that learns patterns from historical medical insurance data and predicts an estimated medical cost for a new patient profile.

The project also focuses on **Explainable AI (XAI)**. Instead of treating the model as a black box, SHAP is used to show which features contributed to a prediction and whether those features pushed the estimated cost higher or lower.

The final trained model is integrated into a **Streamlit web application**, allowing users to enter patient information and receive:

1. An estimated medical cost
2. A patient input summary
3. A SHAP explanation of the prediction
4. A feature contribution table
5. Global feature importance
6. Model evaluation metrics
7. Prediction history during the current session
8. Downloadable prediction results

---

## 🎯 Problem Statement

The objective is to build a regression model that predicts medical insurance charges using demographic and lifestyle-related features.

Given a patient profile:

```text
Age
Sex
BMI
Number of Children
Smoking Status
Region
```

the system predicts:

```text
Estimated Medical Insurance Cost
```

The problem can be represented mathematically as:

```text
Medical Cost = f(age, sex, bmi, children, smoker, region)
```

where `f` is learned from historical training data.

---

## 🎯 Project Objectives

The major objectives of this project are:

- Understand the medical insurance dataset
- Perform data quality checks
- Explore relationships between features and medical charges
- Identify important patterns and potential outliers
- Preprocess numerical and categorical features
- Train multiple regression models
- Compare model performance
- Use cross-validation
- Perform hyperparameter tuning
- Select a final regression model
- Save the trained model using Joblib
- Use SHAP for model explainability
- Build an interactive Streamlit application
- Provide real-time predictions
- Explain individual predictions
- Present the project in a portfolio-ready structure

---

# ✨ Key Features

| Feature | Description |
|---|---|
| 🧹 Data Cleaning | Checks data quality, missing values, duplicates and data types |
| 📊 EDA | Explores distributions, relationships, correlations and patterns |
| 🔧 Preprocessing | Scales numerical variables and encodes categorical variables |
| 🤖 Regression | Trains multiple machine learning regression algorithms |
| 🔄 Cross-Validation | Estimates model performance across multiple folds |
| 🎛️ Hyperparameter Tuning | Searches for better model configurations |
| 🏆 Model Selection | Selects the best-performing model using regression metrics |
| 💰 Cost Prediction | Predicts estimated medical insurance charges |
| 🔍 SHAP XAI | Explains global and individual model predictions |
| 📈 Feature Importance | Shows influential features |
| 🌐 Streamlit | Provides an interactive web interface |
| 🕘 Prediction History | Keeps predictions during the active Streamlit session |
| 📥 Download | Allows prediction results to be downloaded as CSV |
| 💾 Model Persistence | Saves the trained pipeline as a `.pkl` file |

---

# 📊 Dataset

This project is designed around the commonly used **Medical Cost Personal Dataset / Insurance Dataset** used for regression demonstrations.

The dataset contains demographic, lifestyle and geographic information about insurance beneficiaries along with their medical insurance charges.

### Expected dataset file

```text
data/insurance.csv
```

### Expected columns

```text
age
sex
bmi
children
smoker
region
charges
```

> If your local dataset uses a different target name, update the `TARGET` variable and the preprocessing/application code consistently.

---

# 🧾 Features

## Numerical Features

### `age`

Age of the insurance beneficiary.

Example:

```text
25
35
52
64
```

### `bmi`

Body Mass Index.

Example:

```text
22.5
28.4
31.7
```

### `children`

Number of dependent children.

Example:

```text
0
1
2
3
```

---

## Categorical Features

### `sex`

Gender of the beneficiary.

Typical values:

```text
male
female
```

### `smoker`

Smoking status.

Typical values:

```text
yes
no
```

### `region`

Residential region.

Typical values:

```text
northeast
northwest
southeast
southwest
```

---

# 🎯 Target Variable

The target variable is:

```text
charges
```

It represents the medical insurance charge/cost associated with the beneficiary.

This is a **continuous numerical variable**, making the problem a **supervised regression problem**.

---

# 🧠 Machine Learning Workflow

The complete workflow is:

```text
                  🏥 Insurance Dataset
                          │
                          ▼
                ┌───────────────────┐
                │ Data Understanding│
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Data Quality Check│
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │       EDA         │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Data Preprocessing│
                └─────────┬─────────┘
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
       Numerical Data             Categorical Data
             │                         │
             ▼                         ▼
       StandardScaler             OneHotEncoder
             │                         │
             └────────────┬────────────┘
                          ▼
                ┌───────────────────┐
                │ Regression Models │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Model Evaluation  │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Cross Validation  │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Hyperparameter    │
                │ Tuning             │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │   Final Model     │
                └─────────┬─────────┘
                          │
                  ┌───────┴────────┐
                  ▼                ▼
             Prediction         SHAP XAI
                  │                │
                  └───────┬────────┘
                          ▼
                ┌───────────────────┐
                │ Streamlit App     │
                └───────────────────┘
```

---

# 🔎 Exploratory Data Analysis

The EDA stage is used to understand the structure and behavior of the dataset before model training.

The analysis includes:

### Dataset Inspection

- Number of rows
- Number of columns
- Data types
- Sample records
- Descriptive statistics

### Data Quality

- Missing values
- Duplicate records
- Invalid values
- Unique values
- Numerical ranges

### Distribution Analysis

The project examines distributions of:

- Age
- BMI
- Children
- Medical charges

### Relationship Analysis

Important relationships investigated include:

- Age vs charges
- BMI vs charges
- Smoking status vs charges
- Number of children vs charges
- Region vs charges
- Sex vs charges

### Correlation Analysis

Numerical relationships are examined to understand which variables have stronger relationships with medical charges.

---

# 🧹 Data Preprocessing

The project uses a preprocessing pipeline to ensure that transformations applied during training are also applied consistently during prediction.

## Numerical preprocessing

Numerical features:

```text
age
bmi
children
```

are processed using:

```text
StandardScaler
```

This transforms numerical variables to a comparable scale.

---

## Categorical preprocessing

Categorical features:

```text
sex
smoker
region
```

are transformed using:

```text
OneHotEncoder
```

This converts categorical values into machine-readable numerical representations.

---

## ColumnTransformer

The numerical and categorical transformations are combined using:

```text
ColumnTransformer
```

The overall preprocessing structure is:

```text
Input Data
    │
    ├── Numerical Features
    │       ↓
    │   StandardScaler
    │
    └── Categorical Features
            ↓
       OneHotEncoder
```

---

# 🔀 Train/Test Split

The dataset is separated into training and testing subsets.

Typical configuration used in this project:

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
```

This means:

```text
80% → Training Data
20% → Testing Data
```

The fixed `random_state=42` provides reproducibility.

---

# 🤖 Machine Learning Models

The project can evaluate multiple regression algorithms.

## 1. Linear Regression

A simple baseline regression algorithm.

Advantages:

- Easy to interpret
- Fast to train
- Useful as a baseline

---

## 2. Ridge Regression

A regularized version of linear regression.

It helps reduce the impact of large coefficients and can improve generalization.

---

## 3. Random Forest Regressor

An ensemble of decision trees.

Advantages:

- Captures nonlinear relationships
- Handles feature interactions
- Provides feature importance
- Robust against many types of noise

---

## 4. Gradient Boosting Regressor

Builds an ensemble of weak learners sequentially, where each new model attempts to reduce previous errors.

---

## 5. XGBoost Regressor

XGBoost is a gradient boosting algorithm designed for strong predictive performance.

Potential advantages:

- Strong performance on tabular data
- Captures nonlinear relationships
- Handles feature interactions
- Supports regularization
- Provides feature importance

> The exact final model should be stated based on the model actually selected during your training and evaluation process. Do not claim XGBoost is the final model unless the Part 5 model-selection results confirm it.

---

# 📏 Model Evaluation

Regression models are evaluated using three primary metrics.

## MAE — Mean Absolute Error

```text
MAE = mean(|actual - predicted|)
```

MAE represents the average absolute difference between actual and predicted costs.

Lower is better.

---

## RMSE — Root Mean Squared Error

```text
RMSE = sqrt(mean((actual - predicted)^2))
```

RMSE gives more weight to large errors.

Lower is better.

---

## R² Score

R² measures the proportion of variance in the target that is explained by the model.

A higher value generally indicates better explanatory performance.

---

# 🔄 Cross-Validation and Hyperparameter Tuning

To obtain a more reliable estimate of model performance, cross-validation can be used.

Example:

```text
K-Fold Cross Validation

Fold 1
Fold 2
Fold 3
Fold 4
Fold 5
```

The project can use techniques such as:

- `KFold`
- `cross_val_score`
- `GridSearchCV`
- `RandomizedSearchCV`

Hyperparameter tuning is performed to identify configurations that improve validation performance while reducing overfitting.

---

# 🏆 Final Model

After comparing candidate models, the best-performing model is saved as:

```text
models/final_medical_cost_model.pkl
```

The saved object is preferably the complete preprocessing + model pipeline:

```text
Pipeline
│
├── preprocessor
│   ├── StandardScaler
│   └── OneHotEncoder
│
└── model
    └── Final Regression Model
```

Saving the complete pipeline ensures that new input data receives the same preprocessing used during training.

---

# 🔍 Explainable AI with SHAP

## What is SHAP?

SHAP stands for:

```text
SHapley Additive exPlanations
```

SHAP provides a method for understanding how individual features contribute to a model prediction.

It helps answer:

> "Why did the model make this prediction?"

---

# 🌎 Global SHAP Explanation

Global SHAP analysis determines which features have the largest average influence across the test dataset.

The project calculates:

```text
Mean Absolute SHAP Value
```

Higher values indicate greater average influence on model predictions.

Example interpretation:

```text
Feature          Influence

smoker            ███████████████
age               █████████
bmi               ███████
children          ███
region            ██
sex               █
```

> This is an illustrative example. The actual feature ranking must come from the trained model.

---

# 🎯 Local SHAP Explanation

SHAP is also used to explain a single patient's prediction.

Conceptually:

```text
Base Prediction
      │
      ├── Feature A → increases cost
      ├── Feature B → increases cost
      ├── Feature C → decreases cost
      ├── Feature D → increases cost
      │
      ▼
Final Prediction
```

This makes the model more transparent.

---

# 📊 SHAP Waterfall Plot

The Streamlit application displays a SHAP waterfall explanation for an individual prediction.

The waterfall plot shows:

- Base/expected model output
- Positive feature contributions
- Negative feature contributions
- Final prediction

---

# 🌐 Streamlit Application

The trained model is deployed through Streamlit.

The application provides an interactive interface for entering patient information.

### Inputs

```text
Age
Sex
BMI
Number of Children
Smoking Status
Region
```

### Outputs

```text
💰 Predicted Medical Cost
🔍 SHAP Explanation
📊 Feature Contribution Table
📈 Model Performance
🌎 Global Feature Importance
🕘 Prediction History
📥 Downloadable Prediction
```

---

# 🖥️ Application Workflow

```text
User enters patient information
             │
             ▼
      Input validation
             │
             ▼
     Preprocessing Pipeline
             │
             ▼
       Trained ML Model
             │
             ▼
      Predicted Cost
             │
        ┌────┴────┐
        ▼         ▼
   Prediction    SHAP
                  │
                  ▼
          Explanation
```

---

# 📁 Project Structure

```text
Medical-Cost-Prediction/
│
├── 📁 data/
│   └── insurance.csv
│
├── 📁 notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation_tuning.ipynb
│   └── 06_shap_explainability.ipynb
│
├── 📁 models/
│   ├── final_medical_cost_model.pkl
│   ├── final_model_report.csv
│   └── shap_feature_importance.csv
│
├── 📁 src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── prediction.py
│   └── explainability.py
│
├── 📁 assets/
│   ├── app_home.png
│   ├── shap_explanation.png
│   └── feature_importance.png
│
├── 📄 app.py
├── 📄 requirements.txt
├── 📄 .gitignore
└── 📄 README.md
```

> If you have not created the `src/` or `assets/` directories yet, you can omit them until they are actually used.

---

# 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing, models and evaluation |
| XGBoost | Gradient boosting regression |
| SHAP | Explainable AI |
| Joblib | Model serialization |
| Streamlit | Web application |

---

# 📦 Installation

## Prerequisites

Recommended:

```text
Python 3.10+
pip
Git
```

---

## 1. Clone the repository

Replace `YOUR_USERNAME` with your GitHub username:

```bash
git clone https://github.com/YOUR_USERNAME/medical-cost-prediction.git
```

Move into the project:

```bash
cd medical-cost-prediction
```

---

## 2. Create a virtual environment

### Windows

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv venv
```

Activate:

```bash
source venv/bin/activate
```

---

## 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Example `requirements.txt`:

```text
pandas
numpy
scikit-learn
xgboost
shap
joblib
matplotlib
seaborn
streamlit
openpyxl
```

For a reproducible portfolio repository, it is recommended to eventually pin package versions after confirming the exact working environment.

---

# ▶️ Running the Project

## Run the Streamlit application

From the project root:

```bash
python -m streamlit run app.py
```

The application should be available at:

```text
http://localhost:8501
```

---

# 🧑‍💻 Using the Streamlit App

1. Start the application.
2. Enter patient information in the sidebar.
3. Select:
   - Age
   - Sex
   - BMI
   - Number of children
   - Smoking status
   - Region
4. Click:

```text
🔮 Predict Medical Cost
```

5. View the predicted medical cost.
6. Review the patient summary.
7. Examine the SHAP waterfall plot.
8. Review feature-level SHAP contributions.
9. Review model performance.
10. Explore global feature importance.
11. Download the prediction if required.

---

# 💾 Model Files

## `final_medical_cost_model.pkl`

Contains the final trained preprocessing + model pipeline.

The pipeline is loaded by Streamlit using Joblib.

Example:

```python
import joblib

model = joblib.load(
    "models/final_medical_cost_model.pkl"
)
```

---

## `final_model_report.csv`

Stores the final model evaluation metrics, such as:

```text
Test MAE
Test RMSE
Test R²
```

The exact column names depend on the implementation used during model evaluation.

---

## `shap_feature_importance.csv`

Stores global SHAP feature importance.

Typical structure:

```text
Feature
Mean_Absolute_SHAP
```

---

# 📓 Notebook Guide

## `01_data_understanding.ipynb`

Purpose:

- Load dataset
- Inspect shape
- Inspect columns
- Check data types
- Check missing values
- Check duplicates
- Generate descriptive statistics
- Separate features and target

---

## `02_eda.ipynb`

Purpose:

- Analyze feature distributions
- Analyze target distribution
- Detect potential outliers
- Study feature-target relationships
- Analyze smoking status
- Analyze BMI
- Analyze age
- Analyze regional differences
- Create visualizations

---

## `03_preprocessing.ipynb`

Purpose:

- Define `X` and `y`
- Split training and testing data
- Identify numerical columns
- Identify categorical columns
- Build `ColumnTransformer`
- Apply scaling
- Apply one-hot encoding
- Prepare the modeling pipeline

---

## `04_model_training.ipynb`

Purpose:

- Train baseline models
- Train ensemble models
- Compare regression algorithms
- Generate predictions
- Evaluate initial model performance
- Save candidate models

---

## `05_model_evaluation_tuning.ipynb`

Purpose:

- Compare model metrics
- Perform cross-validation
- Tune hyperparameters
- Evaluate tuned models
- Select final model
- Save final pipeline
- Save evaluation metrics

---

## `06_shap_explainability.ipynb`

Purpose:

- Load the final model
- Create SHAP explainer
- Calculate SHAP values
- Generate global feature importance
- Generate individual explanations
- Create SHAP waterfall plots
- Save SHAP importance results

---

# 🧪 Example Prediction

Example input:

```text
Age       = 35
Sex       = male
BMI       = 28.5
Children  = 2
Smoker    = no
Region    = southeast
```

The application produces:

```text
💰 Predicted Medical Cost

$X,XXX.XX
```

The exact value depends on the trained model and dataset.

The application then explains the prediction using SHAP.

---

# 📸 Screenshots

Create an `assets` directory:

```text
assets/
├── app_home.png(https://github.com/Vinayaak42/medical-cost-prediction-xgboost-shap/blob/main/Final_output.png)
├── shap_explanation.png
└── feature_importance.png
```

Then add screenshots to this README.

## Main Application

![Medical Cost Prediction Application](assets/app_home.png)

## SHAP Explanation

![SHAP Explanation](assets/shap_explanation.png)

## Feature Importance

![Feature Importance](assets/feature_importance.png)

> Replace these files with actual screenshots from your application.

---

# 📈 Results

After running the complete training pipeline, add your actual final metrics here.

Example format:

| Metric | Value |
|---|---:|
| Test MAE | `XX.XX` |
| Test RMSE | `XX.XX` |
| Test R² | `0.XXXX` |

### Model comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | — | — | — |
| Ridge Regression | — | — | — |
| Random Forest | — | — | — |
| Gradient Boosting | — | — | — |
| XGBoost | — | — | — |

> Replace the placeholders with the actual values generated by your notebooks. Do not manually invent performance numbers.

---

# 🔧 Important Implementation Notes

## 1. Keep preprocessing and prediction consistent

The same preprocessing used during training must be used when predicting new records.

That is why the project saves the complete pipeline rather than only the regression model.

---

## 2. Keep package versions compatible

Serialized Scikit-learn and XGBoost models can be sensitive to package versions.

If a model is trained with one environment and loaded in another, compatibility warnings or errors may occur.

For a production-ready repository, record the working package versions.

You can generate them with:

```bash
python -m pip freeze > requirements.txt
```

Review the generated file before committing it.

---

## 3. Streamlit model caching

The Streamlit application uses caching to avoid repeatedly loading the model.

When caching the SHAP explainer, sklearn pipelines may not hash correctly.

A suitable implementation is:

```python
@st.cache_resource
def create_explainer(_model):
    trained_model = _model.named_steps["model"]
    return shap.TreeExplainer(trained_model)
```

The leading underscore tells Streamlit not to hash the pipeline argument.

---

## 4. Clear Streamlit cache if necessary

If the application behaves as though it is using an old object:

```bash
python -m streamlit cache clear
```

Then restart:

```bash
python -m streamlit run app.py
```

---

# 🐛 Troubleshooting

## `ModuleNotFoundError: No module named 'xgboost'`

Run:

```bash
python -m pip install xgboost
```

---

## `ModuleNotFoundError: No module named 'shap'`

Run:

```bash
python -m pip install shap
```

---

## `streamlit is not recognized`

Instead of:

```bash
streamlit run app.py
```

use:

```bash
python -m streamlit run app.py
```

---

## Model cannot be loaded

Verify that this file exists:

```text
models/final_medical_cost_model.pkl
```

Then test:

```bash
python -c "import joblib; m=joblib.load('models/final_medical_cost_model.pkl'); print(type(m)); print(m.named_steps)"
```

---

## SHAP explanation fails

First verify the underlying model:

```python
trained_model = model.named_steps["model"]

print(type(trained_model))
```

For tree-based models such as Random Forest or XGBoost, `shap.TreeExplainer` is generally appropriate.

---

## Streamlit caching error

If you see an error similar to:

```text
Cannot hash argument 'model'
```

use:

```python
@st.cache_resource
def create_explainer(_model):
    ...
```

Then restart Streamlit.

---

# ⚠️ Limitations

This project has several limitations.

### Dataset limitations

The model learns from the available historical dataset. It may not generalize to populations that differ substantially from the training data.

### Feature limitations

The dataset contains a limited number of predictors. Real-world insurance pricing can depend on many additional factors.

### Prediction uncertainty

The application provides a point estimate rather than a guaranteed future cost.

### Data quality

Model performance depends on the quality, representativeness and correctness of the training data.

### Explainability

SHAP explains the model's behavior; it does not establish medical causation.

---

# 🔮 Future Improvements

Potential future improvements include:

- [ ] Add more real-world medical and insurance features
- [ ] Add automated data validation
- [ ] Add automated model retraining
- [ ] Add MLflow experiment tracking
- [ ] Add model versioning
- [ ] Add FastAPI prediction endpoint
- [ ] Dockerize the application
- [ ] Deploy the Streamlit application
- [ ] Add CI/CD with GitHub Actions
- [ ] Add interactive Plotly charts
- [ ] Add prediction confidence/uncertainty estimates
- [ ] Add persistent prediction history database
- [ ] Add user authentication
- [ ] Add model monitoring
- [ ] Add data drift detection
- [ ] Add automated testing
- [ ] Add a model performance dashboard

---

# 📚 Learning Outcomes

This project provides hands-on experience with:

### Python

- Functions
- Classes
- File handling
- Virtual environments
- Package management

### Data Science

- Pandas
- NumPy
- Data cleaning
- Data exploration
- Statistical analysis

### Machine Learning

- Supervised learning
- Regression
- Feature preprocessing
- Train/test splitting
- Cross-validation
- Hyperparameter tuning
- Model evaluation

### Machine Learning Engineering

- Scikit-learn Pipelines
- ColumnTransformer
- Model serialization
- Reusable prediction logic
- Model artifact management

### Explainable AI

- SHAP
- Global feature importance
- Local feature explanations
- Waterfall plots
- Feature contribution analysis

### Deployment

- Streamlit
- Interactive UI
- Model inference
- Caching
- Downloadable predictions

### Software Development

- Git
- GitHub
- Project organization
- Documentation
- Reproducibility

---

# 🔐 Data and Privacy

This project is intended to work with a public educational dataset.

Do not commit real patient information, personally identifiable information (PII), protected health information (PHI), API keys, passwords, credentials or confidential company data to the repository.

Use `.gitignore` to exclude sensitive or generated files when necessary.

Example:

```text
# Python
__pycache__/
*.py[cod]

# Virtual environment
venv/
.venv/

# Jupyter
.ipynb_checkpoints/

# Environment variables
.env

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db

# Generated files
*.log
```

---

# ⚠️ Disclaimer

This project is intended for **educational, portfolio and machine-learning demonstration purposes only**.

The predicted medical cost is an estimate generated by a machine learning model based on historical data.

It is **not**:

- A medical diagnosis
- A medical recommendation
- A treatment recommendation
- A guaranteed insurance quotation
- Professional financial advice
- A replacement for a healthcare or insurance professional

Actual insurance costs may depend on many additional factors.

---

# 👨‍💻 Author

## Vinayak Kesti

**Aspiring Data Scientist | Machine Learning | Python | SQL | Power BI**

Interested in:

- Data Science
- Machine Learning
- Artificial Intelligence
- Explainable AI
- Data Analytics
- MLOps

### Connect

- 💼 LinkedIn: `YOUR_LINKEDIN_URL`
- 🐙 GitHub: `YOUR_GITHUB_URL`

Replace the placeholders above with your actual profile URLs before publishing.

---

# ⭐ Support

If you found this project useful:

- ⭐ Star the repository
- 🍴 Fork the repository
- 🐛 Open an issue for bugs
- 💡 Suggest improvements
- 🔀 Submit a pull request

---

# 🙏 Acknowledgements

Thanks to the open machine learning and Python communities for the tools and libraries that make projects like this possible.

Special thanks to the maintainers and contributors of:

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn
- Joblib
- Streamlit

---

# 📜 License

This project is available under the MIT License.

If you use the MIT License, create a `LICENSE` file in the repository containing the standard MIT License text and update the copyright holder/year as appropriate.

---

# ⭐ Project Summary

```text
🏥 Medical Cost Prediction
│
├── 📊 Data Analysis
├── 🧹 Data Preprocessing
├── 🤖 Regression Models
├── 🔄 Cross Validation
├── 🎛️ Hyperparameter Tuning
├── 🏆 Model Selection
├── 💾 Model Serialization
├── 🔍 SHAP Explainable AI
├── 🌐 Streamlit Deployment
├── 📈 Model Evaluation
└── 📥 Prediction Export
```

### Built with ❤️ using Python, Machine Learning, Explainable AI and Streamlit.
