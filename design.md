# Design Document — Machine Learning Prediction Projects

## 1. System Architecture

The projects follow a standard machine learning pipeline:

```text
Dataset
   ↓
Data Loading
   ↓
Data Inspection
   ↓
Data Cleaning
   ↓
Exploratory Data Analysis
   ↓
Feature Engineering
   ↓
Feature Encoding / Scaling
   ↓
Train/Test Split
   ↓
Model Training
   ↓
Prediction
   ↓
Evaluation
   ↓
Visualization
   ↓
Model Interpretation
   ↓
Model Comparison
   ↓
Final Recommendation
```

---

# 2. Task 1 Design — House Price Prediction

## 2.1 Input

The system accepts a house dataset containing features such as:

```text
Area
Location
Rooms
Age
...
Price
```

The exact columns depend on the selected dataset.

## 2.2 Data Processing Design

### Step 1 — Load Data

Use pandas:

```text
CSV Dataset
     ↓
pd.read_csv()
     ↓
DataFrame
```

### Step 2 — Inspect Data

Perform:

```text
head()
tail()
shape
info()
describe()
isnull().sum()
duplicated().sum()
```

### Step 3 — Clean Data

Numerical missing values:

```text
Median / appropriate statistical value
```

Categorical missing values:

```text
Mode / explicit category
```

Duplicates should be identified and handled appropriately.

### Step 4 — Separate Features and Target

```text
X = input features
y = house price
```

### Step 5 — Preprocessing

Use a preprocessing pipeline.

```text
Numerical Features
        ↓
Missing Value Imputation
        ↓
Optional Scaling

Categorical Features
        ↓
Missing Value Imputation
        ↓
One-Hot Encoding
```

Combine the transformations using a scikit-learn `ColumnTransformer`.

## 2.3 EDA Design

### Target Distribution

```text
House Prices
     ↓
Histogram / KDE
     ↓
Identify skewness and unusual values
```

### Correlation Heatmap

```text
Numerical Features
       ↓
Correlation Matrix
       ↓
Heatmap
       ↓
Identify relationships with Price
```

### Feature Analysis

For important numerical variables:

```text
Feature vs Price
      ↓
Scatter Plot
```

For categorical variables:

```text
Category vs Price
      ↓
Box Plot
```

## 2.4 Model Design

```text
Training Data
      ↓
Preprocessing Pipeline
      ↓
LinearRegression()
      ↓
Trained Model
```

The preprocessing and model should preferably be combined in a scikit-learn `Pipeline`.

## 2.5 Evaluation Design

The trained model generates:

```text
X_test
   ↓
Model
   ↓
Predicted Prices
```

Compare:

```text
Actual Price ↔ Predicted Price
```

Calculate:

```text
MSE
RMSE
R²
```

## 2.6 Visualization Design

### Actual vs Predicted

```text
Actual Price
     ↑
     |        •
     |      •
     |    •
     |  •
     |________________→ Predicted Price
```

The closer observations are to the diagonal relationship, the better the predictions.

### Residual Plot

```text
Residual
   ↑
   |  •   •
 0 |--------------------
   |    •   •   •
   +--------------------→ Predicted Price
```

A good regression model should generally show residuals without an obvious systematic pattern.

## 2.7 Coefficient Analysis

After training:

```text
Model Coefficients
       ↓
Feature Names
       ↓
Sort by coefficient
       ↓
Bar Chart
```

Interpret:

```text
Positive coefficient → predicted price increases as feature increases,
holding other modeled variables constant.

Negative coefficient → predicted price decreases as feature increases,
holding other modeled variables constant.
```

Categorical one-hot encoded coefficients must be interpreted relative to the omitted/reference category when applicable.

## 2.8 Optional Regularization

Compare:

```text
Linear Regression
       ↓
Ridge Regression
       ↓
Lasso Regression
```

Compare their test-set performance.

---

# 3. Task 2 Design — Wine Quality Prediction

## 3.1 Input

The system accepts Wine Quality data containing chemical properties such as:

```text
Fixed acidity
Volatile acidity
Citric acid
Residual sugar
Chlorides
Free sulfur dioxide
Total sulfur dioxide
Density
pH
Sulphates
Alcohol
Quality
```

## 3.2 Data Processing

### Load

```text
Wine Quality CSV
       ↓
pandas DataFrame
```

### Inspect

```text
Shape
Data types
Missing values
Duplicates
Statistics
Quality distribution
```

## 3.3 Target Engineering

Original target:

```text
Quality = 3, 4, 5, 6, 7, 8
```

Recommended transformation:

```text
Quality ≤ 5
     ↓
Low

Quality = 6
     ↓
Medium

Quality ≥ 7
     ↓
High
```

The class boundaries should be documented and justified.

## 3.4 Class Distribution

```text
Quality Classes
       ↓
Count Samples
       ↓
Bar Chart
       ↓
Check Imbalance
```

If classes are highly imbalanced, accuracy may provide an incomplete picture.

Therefore, precision, recall, F1-score, and confusion matrices should also be examined.

## 3.5 Feature Scaling

Scaling pipeline:

```text
Training Features
       ↓
StandardScaler
       ↓
Scaled Features
```

Scaling should be applied to SGD and SVC.

For Random Forest, scaling is generally unnecessary because tree-based models do not depend on feature magnitude in the same way.

## 3.6 Train/Test Design

```text
Dataset
   ↓
80/20 Split
   ↓
stratify = y
   ↓
Training Set + Testing Set
```

This preserves approximately the same class proportions in both sets.

---

# 4. Classification Model Design

## 4.1 Random Forest

```text
Training Data
      ↓
Random Forest Classifier
      ↓
Multiple Decision Trees
      ↓
Voting
      ↓
Predicted Class
```

Advantages:

- Handles nonlinear relationships.
- Captures feature interactions.
- Provides feature importance.
- Usually requires little preprocessing.

## 4.2 SGD Classifier

```text
Scaled Training Data
       ↓
SGDClassifier
       ↓
Iterative Optimization
       ↓
Predicted Class
```

Advantages:

- Fast.
- Suitable for large datasets.
- Computationally efficient.

Important consideration:

- Sensitive to feature scaling.
- Performance can depend on hyperparameters.

## 4.3 SVC

```text
Scaled Training Data
       ↓
SVC
       ↓
Decision Boundary
       ↓
Predicted Class
```

Advantages:

- Effective for nonlinear decision boundaries when appropriate kernels are used.
- Often performs well on moderate-sized datasets.

Important consideration:

- Can become computationally expensive as dataset size increases.
- Requires feature scaling.

---

# 5. Evaluation Design

For every classifier:

```text
Test Data
    ↓
Prediction
    ↓
 ┌───────────────┐
 │ Accuracy      │
 │ Precision     │
 │ Recall        │
 │ F1 Score      │
 │ Confusion Mat.│
 └───────────────┘
```

## 5.1 Confusion Matrix

The confusion matrix should show:

```text
Actual Class
      ↓
Predicted Class
```

It should be visualized using a heatmap.

## 5.2 Comparison Table

```text
                    Accuracy   Precision   Recall   F1
Random Forest          —          —          —       —
SGD                    —          —          —       —
SVC                    —          —          —       —
```

The values must be populated from actual test results.

---

# 6. Random Forest Feature Importance

```text
Random Forest
      ↓
feature_importances_
      ↓
Feature + Importance
      ↓
Sort Descending
      ↓
Bar Chart
```

The chart should clearly identify the most influential chemical properties.

---

# 7. Model Selection Design

The final model should not be selected using accuracy alone.

Consider:

```text
Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Training Time
Prediction Time
Interpretability
Dataset Size
```

For an imbalanced dataset, F1-score and class-specific recall should receive particular attention.

---

# 8. Recommended Project Structure

```text
ML_Prediction_Projects/
│
├── README.md
│
├── PRD.md
├── design.md
├── phases.md
│
├── task1_house_price/
│   ├── data/
│   │   └── house_prices.csv
│   │
│   ├── notebooks/
│   │   └── house_price_prediction.ipynb
│   │
│   ├── models/
│   │   └── linear_regression.pkl
│   │
│   └── outputs/
│       ├── plots/
│       └── metrics/
│
└── task2_wine_quality/
    ├── data/
    │   └── winequality.csv
    │
    ├── notebooks/
    │   └── wine_quality_prediction.ipynb
    │
    ├── models/
    │   ├── random_forest.pkl
    │   ├── sgd.pkl
    │   └── svc.pkl
    │
    └── outputs/
        ├── plots/
        └── metrics/
```

---

# 9. Notebook Design

Each notebook should follow a consistent structure:

```text
1. Project Title
2. Objective
3. Dataset Description
4. Import Libraries
5. Load Dataset
6. Dataset Inspection
7. Data Cleaning
8. EDA
9. Feature Engineering
10. Train/Test Split
11. Preprocessing
12. Model Training
13. Predictions
14. Evaluation
15. Visualizations
16. Model Interpretation
17. Model Comparison
18. Conclusion
```

This structure makes both projects easy to understand, evaluate, and maintain.