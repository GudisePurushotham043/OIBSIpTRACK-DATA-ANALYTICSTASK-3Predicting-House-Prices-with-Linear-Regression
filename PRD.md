# PRD — Machine Learning Prediction Projects

## 1. Project Overview

This project consists of two end-to-end machine learning tasks:

1. **Task 1 — Predicting House Prices with Linear Regression**
2. **Task 2 — Wine Quality Prediction**

The objective is to develop practical machine learning skills covering data loading, data cleaning, exploratory data analysis, feature engineering, model training, evaluation, visualization, interpretation, and model comparison.

---

# Task 1 — Predicting House Prices with Linear Regression

## 2. Objective

Build and evaluate a Linear Regression model capable of predicting house prices from property characteristics such as:

- Area
- Location
- Number of rooms
- Age
- Other relevant property features

The project should demonstrate the complete machine learning workflow from raw data to model interpretation.

## 3. Problem Statement

House prices depend on multiple factors including property size, location, number of rooms, age, and other characteristics.

The system should learn the relationship between these features and historical house prices and use the learned relationship to predict prices for previously unseen houses.

This is a **supervised regression problem** because the target variable, house price, is continuous.

## 4. Dataset

A publicly available house-price dataset should be used.

Recommended sources:

- Kaggle House Price Prediction datasets
- Ames Housing Dataset
- House Prices: Advanced Regression Techniques

### Expected Dataset Characteristics

The dataset should contain:

- Numerical features
- Categorical features
- Target variable representing house price
- Potential missing values

## 5. Functional Requirements

### Data Loading

- Load the dataset using pandas.
- Display the first and last few records.
- Display dataset dimensions.
- Display column names and data types.

### Exploratory Data Analysis

Perform:

- Null-value analysis
- Duplicate-value analysis
- Descriptive statistics
- Numerical feature analysis
- Categorical feature analysis
- Target-variable distribution

The distribution of house prices should be visualized using an appropriate plot.

### Feature Selection

Identify important predictors based on:

- Domain knowledge
- Correlation
- Data exploration
- Relationship with the target
- Feature availability

A Markdown section in the notebook must explain why selected features are likely to influence house prices.

### Data Preprocessing

The preprocessing pipeline should:

- Handle missing numerical values.
- Handle missing categorical values.
- Encode categorical variables using One-Hot Encoding.
- Separate features and target.
- Avoid data leakage.

### Correlation Analysis

Create a correlation heatmap to identify relationships between numerical variables and house price.

Highly correlated features should be discussed.

### Train/Test Split

Split the dataset into:

- 80% training data
- 20% testing data

Use a fixed `random_state` to make results reproducible.

### Model Training

Train a:

**Linear Regression**

model using scikit-learn.

### Model Evaluation

Evaluate the model using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Visualization

Create:

1. Actual vs Predicted Price Scatter Plot
2. Residual Plot
3. Target Distribution Plot
4. Correlation Heatmap
5. Coefficient/Feature Impact Chart

### Coefficient Analysis

Analyze Linear Regression coefficients.

Identify:

- Features with the largest positive coefficients
- Features with the largest negative coefficients
- Features with relatively small effects

Explain that coefficient interpretation depends on preprocessing, feature scaling, and the encoded representation of categorical variables.

### Bonus Requirement

Compare Linear Regression with either:

- Ridge Regression
- Lasso Regression

Discuss whether regularization improves generalization.

---

# Task 2 — Wine Quality Prediction

## 6. Objective

Build and compare multiple classification models to predict wine quality based on physicochemical properties.

The models to be trained are:

- Random Forest Classifier
- SGD Classifier
- Support Vector Classifier (SVC)

## 7. Problem Statement

Wine quality is influenced by several chemical properties such as:

- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Total sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol

The goal is to use these properties to classify wine into meaningful quality categories.

This is a **supervised classification problem**.

## 8. Dataset

Use the Wine Quality dataset available from:

- UCI Machine Learning Repository
- Kaggle

Both red and white wine datasets may be considered.

The project should clearly document which dataset is used.

## 9. Functional Requirements

### Data Loading

- Load the dataset using pandas.
- Inspect rows and columns.
- Display data types.
- Check missing values.
- Check duplicate records.
- Display descriptive statistics.

### Class Distribution

Analyze the distribution of original quality scores.

Create a visualization showing the number of samples for each quality score.

Discuss whether the dataset is balanced or imbalanced.

### Exploratory Data Analysis

Perform:

- Distribution plots for chemical features
- Boxplots where appropriate
- Correlation heatmap
- Quality distribution analysis
- Outlier analysis

### Feature Engineering

Convert the original quality scores into meaningful classes.

Recommended 3-class approach:

- **Low:** quality ≤ 5
- **Medium:** quality = 6
- **High:** quality ≥ 7

The selected grouping must be justified in a Markdown cell.

A binary alternative may also be implemented:

- Bad
- Good

### Data Preprocessing

- Separate features and target.
- Handle missing values if present.
- Scale features where required.
- Preserve class proportions during splitting.

Scaling is particularly important for SGD and SVC.

### Train/Test Split

Use:

**80% training / 20% testing**

with:

- Stratification
- Fixed random state

Stratification must be used to preserve class ratios.

## 10. Models

Three classification models must be trained.

### Model 1 — Random Forest

Use:

`RandomForestClassifier`

Random Forest should be used as an ensemble baseline and for feature-importance analysis.

### Model 2 — SGD

Use:

`SGDClassifier`

Scaling should be applied before training.

### Model 3 — SVC

Use:

`SVC`

Scaling should be applied because SVC is sensitive to feature scale.

## 11. Model Evaluation

Each model must be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification Report
- Confusion Matrix

### Comparison Table

Create a table containing:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Random Forest | | | | |
| SGD | | | | |
| SVC | | | | |

Actual values must be generated after model execution.

## 12. Feature Importance

For Random Forest:

- Extract feature importances.
- Sort features by importance.
- Display the top features in a bar chart.
- Explain which chemical properties contribute most to classification.

## 13. Deployment Recommendation

Select the most suitable model based on:

- F1-score
- Accuracy
- Generalization
- Computational cost
- Interpretability
- Prediction requirements

The highest accuracy alone should not automatically determine the final model, especially if classes are imbalanced.

---

# 14. Non-Functional Requirements

## Reproducibility

- Use fixed random states.
- Document dataset source.
- Document package versions where practical.

## Maintainability

Code should be organized into logical notebook sections or reusable Python modules.

## Readability

- Use meaningful variable names.
- Add comments where required.
- Use Markdown explanations.
- Avoid unnecessary duplicated code.

## Visualization

Charts should have:

- Meaningful titles
- Axis labels
- Legends where required
- Readable formatting

## Performance

Models should train within a reasonable time on a normal student/laptop environment.

---

# 15. Technology Stack

## Task 1

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- Jupyter Notebook

## Task 2

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- Jupyter Notebook

---

# 16. Expected Deliverables

### Task 1

- House price dataset
- Jupyter Notebook
- EDA visualizations
- Preprocessing pipeline
- Linear Regression model
- Evaluation metrics
- Actual vs Predicted plot
- Residual plot
- Coefficient analysis
- Optional Ridge/Lasso comparison
- Final conclusion

### Task 2

- Wine Quality dataset
- Jupyter Notebook
- EDA visualizations
- Feature-engineered target
- Random Forest model
- SGD model
- SVC model
- Classification reports
- Confusion matrices
- Feature importance chart
- Model comparison table
- Final recommendation

---

# 17. Success Criteria

The project is considered successful when:

- Data is correctly loaded and inspected.
- Missing values and categorical variables are handled appropriately.
- EDA is completed.
- Features are appropriately selected or engineered.
- Required models train successfully.
- Evaluation metrics are calculated correctly.
- Required visualizations are generated.
- Model results are interpreted rather than simply displayed.
- Models are compared objectively.
- Final conclusions are supported by experimental results.