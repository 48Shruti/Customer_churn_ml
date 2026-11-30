# Telco Customer Churn Prediction Using Machine Learning

## 1. Project Overview

Customer Churn Prediction is a Machine Learning classification project that predicts whether a customer is likely to leave a telecommunications company.

This project uses customer demographic information, account details, subscribed services, contract types, and billing information to identify customers who may discontinue their services.

The main objective is to implement and compare different Machine Learning classification algorithms and identify the best-performing model based on accuracy.

## 2. Problem Statement

Telecommunication companies face challenges in retaining customers. Losing customers can negatively affect business revenue and growth.

This project develops a Machine Learning model that analyzes customer information and predicts whether a customer will:

- **Churn (1):** Customer leaves the company.
- **Not Churn (0):** Customer continues using the services.

The prediction can help businesses identify customers at risk and develop customer retention strategies.

## 3. Dataset Information

- **Dataset Name:** Telco Customer Churn
- **Source:** Kaggle
- **Dataset Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **File Name:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Total Records:** 7,043
- **Total Original Columns:** 21
- **Target Variable:** Churn

### Dataset Features

| Feature | Description |
|---|---|
| customerID | Unique customer identifier |
| gender | Customer gender |
| SeniorCitizen | Whether customer is a senior citizen |
| Partner | Whether customer has a partner |
| Dependents | Whether customer has dependents |
| tenure | Number of months with the company |
| PhoneService | Phone service subscription |
| MultipleLines | Multiple phone lines subscription |
| InternetService | Internet service type |
| OnlineSecurity | Online security subscription |
| OnlineBackup | Online backup subscription |
| DeviceProtection | Device protection subscription |
| TechSupport | Technical support subscription |
| StreamingTV | Streaming TV subscription |
| StreamingMovies | Streaming movies subscription |
| Contract | Contract type |
| PaperlessBilling | Paperless billing status |
| PaymentMethod | Customer payment method |
| MonthlyCharges | Monthly customer charges |
| TotalCharges | Total customer charges |
| Churn | Target variable |

## 4. Technologies and Libraries

The following technologies and libraries are used:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## 5. Project Workflow

The project follows these steps:

1. Import required libraries.
2. Load the dataset.
3. Perform initial data exploration.
4. Check missing values.
5. Check duplicate records.
6. Convert TotalCharges into numeric format.
7. Handle missing values.
8. Perform Exploratory Data Analysis (EDA).
9. Remove unnecessary columns.
10. Encode the target variable.
11. Separate independent and dependent variables.
12. Split the dataset into training and testing sets.
13. Perform feature scaling.
14. Apply categorical encoding.
15. Train multiple Machine Learning algorithms.
16. Evaluate model performance.
17. Perform hyperparameter tuning.
18. Generate a confusion matrix.
19. Compare model accuracy.

## 6. Data Preprocessing

### 6.1 Missing Value Handling

- Checked missing values using `isnull().sum()`.
- Converted `TotalCharges` into numeric format using `pd.to_numeric()`.
- Replaced invalid and missing values with 0.

### 6.2 Duplicate Checking

Checked duplicate records using:

```python
df.duplicated().sum()
```

### 6.3 Feature Selection

Removed the `customerID` column because it is a unique customer identifier.

### 6.4 Target Encoding

Converted the target variable into numerical format:

- Yes = 1
- No = 0

### 6.5 Feature Encoding

Used `OneHotEncoder` to convert categorical variables into numerical representations.

### 6.6 Feature Scaling

Applied `StandardScaler` to standardize numerical features.

### 6.7 Train-Test Split

The dataset was divided into:

- Training Data: 80%
- Testing Data: 20%
- Random State: 42
- Stratified Sampling: Yes

## 7. Exploratory Data Analysis (EDA)

The following visualizations were created using Matplotlib and Seaborn:

### 1. Customer Churn Distribution

Analyzes the distribution of customers who churned and customers who continued using the services.

### 2. Churn by Contract Type

Compares customer churn across different contract types.

### 3. Monthly Charges vs Churn

Analyzes the relationship between monthly charges and customer churn using a box plot.

## 8. Machine Learning Algorithms

The following classification algorithms were implemented:

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification algorithm |
| Decision Tree | Tree-based classification algorithm |
| Random Forest | Ensemble learning algorithm |
| Support Vector Machine (SVM) | Margin-based classification algorithm |
| K-Nearest Neighbors (KNN) | Distance-based classification algorithm |
| XGBoost | Gradient boosting algorithm |
| Gradient Boosting | Ensemble boosting algorithm |

## 9. Model Evaluation

All models were evaluated using the test dataset.

The primary evaluation metric presented in this project is **Accuracy**.

Accuracy measures the percentage of correctly predicted customer records out of the total test records.

## 10. Model Accuracy Comparison

The following table presents the actual accuracy results obtained from the project notebook.

| Model | Accuracy |
|---|---:|
| Logistic Regression | 80.55% |
| Decision Tree | 72.11% |
| Random Forest | 78.64% |
| Support Vector Machine (SVM) | 79.13% |
| K-Nearest Neighbors (KNN) | 76.37% |
| Tuned Logistic Regression | 80.13% |
| XGBoost | 80.55% |
| Gradient Boosting | 80.41% |

### Best Performing Models

- Logistic Regression achieved 80.55% accuracy.
- XGBoost achieved 80.55% accuracy.
- Gradient Boosting achieved 80.41% accuracy.

Logistic Regression and XGBoost achieved the highest accuracy among the evaluated models.

## 11. Hyperparameter Tuning

GridSearchCV was implemented to optimize Logistic Regression.

### Parameters Used

```python
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'solver': ['liblinear', 'lbfgs']
}
```

### GridSearchCV Configuration

- Cross-validation: 5 folds
- Scoring: F1 Score
- Parallel Processing: `n_jobs=-1`
- Maximum Iterations: 1000

### Best Parameters Obtained

```python
{
    'C': 100,
    'solver': 'liblinear'
}
```

### Best Cross-Validation F1 Score

```text
0.59937
```

The tuned Logistic Regression model achieved 80.13% accuracy on the test dataset.

## 12. Confusion Matrix

A confusion matrix was generated for the tuned Logistic Regression model.

It helps analyze:

- True Positive
- True Negative
- False Positive
- False Negative

This visualization helps understand the classification performance of the model.

## 13. Project Structure

```text
Telco-Customer-Churn/
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── data_read.ipynb
│
└── README.md
```

## 14. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Telco-Customer-Churn
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Run the Notebook

Open `data_read.ipynb` and execute all cells.

## 15. Future Improvements

- Apply SMOTE to handle class imbalance.
- Perform advanced feature selection.
- Optimize hyperparameters for additional algorithms.
- Apply cross-validation to compare models.
- Develop a Streamlit-based customer churn prediction dashboard.
- Deploy the trained Machine Learning model as a web application.

## 16. Conclusion

This project demonstrates an end-to-end Machine Learning classification workflow using the Telco Customer Churn dataset.

Multiple classification algorithms were implemented and compared based on their accuracy.

Logistic Regression and XGBoost achieved the highest accuracy of 80.55%.

The project provides practical experience in data cleaning, exploratory data analysis, feature encoding, feature scaling, classification algorithms, ensemble learning, hyperparameter tuning, and model evaluation.

---

**Project Category:** Machine Learning | Classification | Customer Analytics

**Programming Language:** Python

**Dataset Source:** Kaggle

**Tools:** Jupyter Notebook, Scikit-learn, XGBoost
