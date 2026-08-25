# Project Phases — Machine Learning Prediction Projects

## Phase 1 — Project Setup

### Objectives

Set up the development environment and project structure.

### Tasks

- [ ] Create the project directory.
- [ ] Create separate folders for Task 1 and Task 2.
- [ ] Install Python dependencies.
- [ ] Configure Jupyter Notebook.
- [ ] Create `PRD.md`.
- [ ] Create `design.md`.
- [ ] Create `phases.md`.
- [ ] Create a README file.
- [ ] Verify that all required libraries can be imported.

### Required Libraries

```text
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
```

### Deliverable

Working Python/Jupyter environment.

---

# Phase 2 — Dataset Collection

## Task 1

- [ ] Search for a suitable House Price Prediction dataset.
- [ ] Download the Ames Housing or another suitable house-price dataset.
- [ ] Store the dataset in `task1_house_price/data/`.
- [ ] Record the dataset source.
- [ ] Verify the target variable is house price.

## Task 2

- [ ] Obtain the Wine Quality dataset.
- [ ] Download it from UCI or Kaggle.
- [ ] Store it in `task2_wine_quality/data/`.
- [ ] Record whether red wine, white wine, or both datasets are used.
- [ ] Verify the quality column.

### Deliverable

Cleanly organized datasets with documented sources.

---

# Phase 3 — Data Loading and Inspection

## Task 1

- [ ] Import pandas and required libraries.
- [ ] Load the house-price dataset.
- [ ] Display the first five rows.
- [ ] Display the dataset shape.
- [ ] Display column names.
- [ ] Check data types.
- [ ] Calculate descriptive statistics.
- [ ] Check missing values.
- [ ] Check duplicate records.

## Task 2

- [ ] Load the Wine Quality dataset.
- [ ] Inspect the first five rows.
- [ ] Check dataset dimensions.
- [ ] Inspect data types.
- [ ] Calculate descriptive statistics.
- [ ] Check missing values.
- [ ] Check duplicates.
- [ ] Display quality-score distribution.

### Deliverable

Initial dataset inspection completed.

---

# Phase 4 — Exploratory Data Analysis

## Task 1 — House Prices

- [ ] Plot the distribution of house prices.
- [ ] Analyze numerical features.
- [ ] Analyze categorical features.
- [ ] Identify potential outliers.
- [ ] Generate correlation matrix.
- [ ] Create correlation heatmap.
- [ ] Identify features strongly associated with price.
- [ ] Add Markdown explanation of important predictors.

## Task 2 — Wine Quality

- [ ] Plot distributions of chemical features.
- [ ] Create boxplots where useful.
- [ ] Plot quality-score distribution.
- [ ] Generate correlation matrix.
- [ ] Create correlation heatmap.
- [ ] Identify highly correlated variables.
- [ ] Analyze class imbalance.
- [ ] Document potential outliers.

### Deliverable

Complete EDA section with charts and written observations.

---

# Phase 5 — Data Cleaning

## Task 1

- [ ] Handle missing numerical values.
- [ ] Handle missing categorical values.
- [ ] Handle duplicates.
- [ ] Check invalid values.
- [ ] Verify the target variable.
- [ ] Confirm that cleaning does not introduce data leakage.

## Task 2

- [ ] Check missing values.
- [ ] Handle duplicates where appropriate.
- [ ] Check invalid chemical measurements.
- [ ] Verify target values.
- [ ] Confirm class labels.

### Deliverable

Clean datasets ready for preprocessing.

---

# Phase 6 — Feature Engineering

## Task 1

- [ ] Separate features from house price.
- [ ] Identify numerical features.
- [ ] Identify categorical features.
- [ ] Select meaningful predictors.
- [ ] Document feature-selection reasoning.
- [ ] Prepare One-Hot Encoding for categorical variables.
- [ ] Build a preprocessing pipeline.

## Task 2

- [ ] Separate chemical features from quality.
- [ ] Analyze original quality scores.
- [ ] Create Low/Medium/High classes.
- [ ] Document class definitions.
- [ ] Compare class frequencies.
- [ ] Decide whether additional feature engineering is useful.
- [ ] Prepare scaling for SGD and SVC.

### Deliverable

Model-ready feature matrix and target variable.

---

# Phase 7 — Train/Test Split

## Task 1

- [ ] Split data into 80% training and 20% testing.
- [ ] Use a fixed `random_state`.
- [ ] Confirm training and testing dimensions.

## Task 2

- [ ] Split data into 80% training and 20% testing.
- [ ] Use stratification.
- [ ] Use a fixed `random_state`.
- [ ] Compare class ratios before and after splitting.

### Deliverable

Training and testing datasets.

---

# Phase 8 — Task 1 Model Development

## Linear Regression

- [ ] Import `LinearRegression`.
- [ ] Create preprocessing pipeline.
- [ ] Train the Linear Regression model.
- [ ] Generate predictions.
- [ ] Store predictions.
- [ ] Calculate MSE.
- [ ] Calculate RMSE.
- [ ] Calculate R² score.

### Bonus

- [ ] Train Ridge Regression.
- [ ] Train Lasso Regression.
- [ ] Compare results with Linear Regression.

### Deliverable

Trained regression models and evaluation metrics.

---

# Phase 9 — Task 1 Visualization and Interpretation

- [ ] Create actual-vs-predicted scatter plot.
- [ ] Add diagonal reference line.
- [ ] Create residual plot.
- [ ] Check residual distribution for systematic patterns.
- [ ] Extract model coefficients.
- [ ] Match coefficients to feature names.
- [ ] Sort coefficients.
- [ ] Create coefficient bar chart.
- [ ] Identify strongest positive effects.
- [ ] Identify strongest negative effects.
- [ ] Explain coefficient interpretation.

### Deliverable

Complete regression analysis.

---

# Phase 10 — Task 2 Model Development

## Random Forest

- [ ] Import `RandomForestClassifier`.
- [ ] Train the model.
- [ ] Generate predictions.
- [ ] Calculate accuracy.
- [ ] Generate classification report.
- [ ] Generate confusion matrix.
- [ ] Extract feature importances.

## SGD

- [ ] Scale training features.
- [ ] Import `SGDClassifier`.
- [ ] Train the model.
- [ ] Generate predictions.
- [ ] Calculate accuracy.
- [ ] Generate classification report.
- [ ] Generate confusion matrix.

## SVC

- [ ] Scale training features.
- [ ] Import `SVC`.
- [ ] Train the model.
- [ ] Generate predictions.
- [ ] Calculate accuracy.
- [ ] Generate classification report.
- [ ] Generate confusion matrix.

### Deliverable

Three trained classification models.

---

# Phase 11 — Task 2 Visualization and Interpretation

- [ ] Create confusion matrix for Random Forest.
- [ ] Create confusion matrix for SGD.
- [ ] Create confusion matrix for SVC.
- [ ] Create Random Forest feature-importance chart.
- [ ] Identify the most important chemical features.
- [ ] Compare class-specific performance.
- [ ] Analyze false predictions.
- [ ] Discuss the impact of class imbalance.

### Deliverable

Complete classification analysis.

---

# Phase 12 — Model Comparison

## Task 1

Compare:

```text
Linear Regression
Ridge
Lasso
```

using:

- [ ] MSE
- [ ] RMSE
- [ ] R²

Select the best-performing model based on test-set results and project requirements.

## Task 2

Compare:

```text
Random Forest
SGD
SVC
```

using:

- [ ] Accuracy
- [ ] Precision
- [ ] Recall
- [ ] F1-score

Create a comparison table.

### Deliverable

Final model comparison.

---

# Phase 13 — Validation and Quality Checks

- [ ] Check for data leakage.
- [ ] Verify preprocessing is applied consistently.
- [ ] Verify train/test split.
- [ ] Verify metrics are calculated on test data.
- [ ] Check plots for correctness.
- [ ] Check feature names against model coefficients/importances.
- [ ] Confirm no unnecessary duplicated code.
- [ ] Run all notebook cells from beginning to end.
- [ ] Ensure the notebook executes without errors.

### Deliverable

Validated notebooks.

---

# Phase 14 — Documentation

## Task 1 Documentation

- [ ] Explain the problem statement.
- [ ] Explain dataset source.
- [ ] Document EDA findings.
- [ ] Explain feature selection.
- [ ] Explain preprocessing.
- [ ] Explain Linear Regression.
- [ ] Report MSE, RMSE, and R².
- [ ] Explain residual analysis.
- [ ] Explain coefficient analysis.
- [ ] Document optional regularization results.
- [ ] Write final conclusion.

## Task 2 Documentation

- [ ] Explain the problem statement.
- [ ] Explain dataset source.
- [ ] Document class distribution.
- [ ] Explain class imbalance.
- [ ] Explain target binning.
- [ ] Explain preprocessing and scaling.
- [ ] Explain all three classifiers.
- [ ] Report evaluation metrics.
- [ ] Explain confusion matrices.
- [ ] Explain Random Forest feature importance.
- [ ] Compare models.
- [ ] Recommend the final model.
- [ ] Write final conclusion.

### Deliverable

Complete project documentation.

---

# Phase 15 — Final Review

- [ ] Verify all PRD requirements.
- [ ] Verify all design requirements.
- [ ] Verify all phases are completed.
- [ ] Verify datasets are included or properly referenced.
- [ ] Verify notebooks execute successfully.
- [ ] Verify all charts are readable.
- [ ] Verify metrics are generated from actual model runs.
- [ ] Verify conclusions are supported by results.
- [ ] Remove unnecessary code and outputs.
- [ ] Save final notebooks.
- [ ] Organize final project folders.

---

# Phase 16 — Final Deliverables

## Task 1

```text
task1_house_price/
├── data/
├── notebooks/
│   └── house_price_prediction.ipynb
├── models/
└── outputs/
```

Final result should contain:

- [ ] Dataset
- [ ] EDA
- [ ] Data preprocessing
- [ ] Feature selection
- [ ] Linear Regression
- [ ] MSE
- [ ] RMSE
- [ ] R²
- [ ] Actual vs Predicted plot
- [ ] Residual plot
- [ ] Coefficient analysis
- [ ] Optional Ridge/Lasso comparison
- [ ] Conclusion

## Task 2

```text
task2_wine_quality/
├── data/
├── notebooks/
│   └── wine_quality_prediction.ipynb
├── models/
└── outputs/
```

Final result should contain:

- [ ] Dataset
- [ ] EDA
- [ ] Class distribution analysis
- [ ] Feature engineering
- [ ] Random Forest
- [ ] SGD
- [ ] SVC
- [ ] Accuracy
- [ ] Classification report
- [ ] Confusion matrices
- [ ] Random Forest feature importance
- [ ] Model comparison
- [ ] Final model recommendation

---

# Final Project Completion Criteria

The project is complete when both tasks demonstrate the complete machine learning lifecycle:

```text
Problem Definition
       ↓
Dataset Collection
       ↓
Data Inspection
       ↓
Data Cleaning
       ↓
EDA
       ↓
Feature Engineering
       ↓
Preprocessing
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
Interpretation
       ↓
Model Comparison
       ↓
Conclusion
```

Both notebooks should be reproducible, clearly documented, and executable from beginning to end without errors.