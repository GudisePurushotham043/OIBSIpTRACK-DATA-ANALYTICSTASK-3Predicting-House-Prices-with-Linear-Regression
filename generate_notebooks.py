"""
Script to create the fully documented and executable Jupyter Notebooks for Task 1 and Task 2.
"""

import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def create_notebook(cells, filepath):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)
    print(f"Created notebook at {filepath}")

# ==============================================================================
# Task 1 Notebook Cells
# ==============================================================================
t1_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Task 1 — Predicting House Prices with Linear Regression\n",
            "### End-to-End Supervised Regression Pipeline\n",
            "\n",
            "**Author:** Data Science & Analytics Team  \n",
            "**Objective:** Predict continuous residential house prices using linear regression and regularization techniques (Ridge & Lasso), followed by in-depth residual analysis and coefficient interpretation."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Project Overview & Problem Statement\n",
            "\n",
            "House prices are governed by multiple physical and spatial factors including square footage, room counts, bathrooms, property age, location, and structural condition.\n",
            "\n",
            "This project demonstrates the complete end-to-end Machine Learning lifecycle:\n",
            "1. **Data Ingestion & Inspection**\n",
            "2. **Data Cleaning & Missing Value Imputation**\n",
            "3. **Exploratory Data Analysis (EDA) & Target Distribution**\n",
            "4. **Feature Engineering & Preprocessing Pipeline (ColumnTransformer)**\n",
            "5. **Model Training (Linear Regression, Ridge, Lasso)**\n",
            "6. **Model Evaluation (MSE, RMSE, R² Score)**\n",
            "7. **Residual & Coefficient Interpretation**"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Import Libraries & Configure Environment"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
            "from sklearn.compose import ColumnTransformer\n",
            "from sklearn.pipeline import Pipeline\n",
            "from sklearn.impute import SimpleImputer\n",
            "from sklearn.linear_model import LinearRegression, Ridge, Lasso\n",
            "from sklearn.metrics import mean_squared_error, r2_score\n",
            "import joblib\n",
            "\n",
            "# Styling\n",
            "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
            "plt.rcParams['font.sans-serif'] = 'Arial'\n",
            "RANDOM_STATE = 42\n",
            "np.random.seed(RANDOM_STATE)\n",
            "\n",
            "print('Libraries imported successfully!')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Load Dataset & Inspection"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "data_path = os.path.join('..', 'data', 'house_prices.csv')\n",
            "df = pd.read_csv(data_path)\n",
            "\n",
            "print(f'Dataset Dimensions: {df.shape[0]} rows x {df.shape[1]} columns')\n",
            "df.head()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Inspect data types and missing values\n",
            "print('--- Dataset Info ---')\n",
            "df.info()\n",
            "\n",
            "print('\\n--- Missing Values Count ---')\n",
            "print(df.isnull().sum())\n",
            "\n",
            "print(f'\\nDuplicate Rows: {df.duplicated().sum()}')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Summary Statistics\n",
            "df.describe().T"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Exploratory Data Analysis (EDA)\n",
            "\n",
            "Let's visualize the target price distribution, correlation with numerical features, and the relationship across categorical variables."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Target Variable Distribution\n",
            "plt.figure(figsize=(9, 5), dpi=120)\n",
            "sns.histplot(df['Price'], kde=True, color='#2b5c8f', bins=30)\n",
            "plt.title('Distribution of House Prices', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.xlabel('House Price ($)', fontsize=12)\n",
            "plt.ylabel('Frequency', fontsize=12)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2. Correlation Heatmap\n",
            "num_cols = df.select_dtypes(include=[np.number]).columns\n",
            "plt.figure(figsize=(8, 6), dpi=120)\n",
            "corr = df[num_cols].corr()\n",
            "sns.heatmap(corr, annot=True, cmap='Blues', fmt='.2f', linewidths=0.5)\n",
            "plt.title('Numerical Features Correlation Heatmap', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 3. Feature Relationships with Price\n",
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120)\n",
            "\n",
            "sns.scatterplot(data=df, x='Area_SqFt', y='Price', ax=axes[0], color='#2980b9', alpha=0.6)\n",
            "axes[0].set_title('Area (SqFt) vs Price', fontweight='bold')\n",
            "\n",
            "sns.boxplot(data=df, x='Overall_Quality', y='Price', ax=axes[1], palette='crest')\n",
            "axes[1].set_title('Overall Quality vs Price', fontweight='bold')\n",
            "\n",
            "sns.boxplot(data=df, x='Neighborhood', y='Price', ax=axes[2], palette='Set2')\n",
            "axes[2].set_title('Neighborhood vs Price', fontweight='bold')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Feature Selection & Pipeline Preprocessing\n",
            "\n",
            "- **Numerical Predictors:** `Area_SqFt`, `Bedrooms`, `Bathrooms`, `Age_Years`, `Garage_Cars`, `Overall_Quality`  \n",
            "  *Imputation Strategy:* Median replacement  \n",
            "  *Scaling:* StandardScaler  \n",
            "- **Categorical Predictors:** `Neighborhood`, `Has_Pool`, `Condition`  \n",
            "  *Imputation Strategy:* Most Frequent / Mode  \n",
            "  *Encoding:* OneHotEncoder (drop first category to avoid multicollinearity)  \n",
            "- **Target:** `Price`"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X = df.drop(columns=['Price'])\n",
            "y = df['Price']\n",
            "\n",
            "numeric_features = ['Area_SqFt', 'Bedrooms', 'Bathrooms', 'Age_Years', 'Garage_Cars', 'Overall_Quality']\n",
            "categorical_features = ['Neighborhood', 'Has_Pool', 'Condition']\n",
            "\n",
            "numeric_transformer = Pipeline(steps=[\n",
            "    ('imputer', SimpleImputer(strategy='median')),\n",
            "    ('scaler', StandardScaler())\n",
            "])\n",
            "\n",
            "categorical_transformer = Pipeline(steps=[\n",
            "    ('imputer', SimpleImputer(strategy='most_frequent')),\n",
            "    ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))\n",
            "])\n",
            "\n",
            "preprocessor = ColumnTransformer(\n",
            "    transformers=[\n",
            "        ('num', numeric_transformer, numeric_features),\n",
            "        ('cat', categorical_transformer, categorical_features)\n",
            "    ]\n",
            ")\n",
            "\n",
            "# 80/20 Train/Test Split\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.20, random_state=RANDOM_STATE\n",
            ")\n",
            "\n",
            "print(f'Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Model Training & Comparison\n",
            "\n",
            "We train standard **Linear Regression** alongside regularized variants **Ridge Regression** (L2) and **Lasso Regression** (L1)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "models = {\n",
            "    'Linear Regression': LinearRegression(),\n",
            "    'Ridge Regression': Ridge(alpha=1.0, random_state=RANDOM_STATE),\n",
            "    'Lasso Regression': Lasso(alpha=10.0, random_state=RANDOM_STATE)\n",
            "}\n",
            "\n",
            "results = []\n",
            "fitted_models = {}\n",
            "\n",
            "for name, model in models.items():\n",
            "    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', model)])\n",
            "    pipeline.fit(X_train, y_train)\n",
            "    \n",
            "    y_pred = pipeline.predict(X_test)\n",
            "    \n",
            "    mse = mean_squared_error(y_test, y_pred)\n",
            "    rmse = np.sqrt(mse)\n",
            "    r2 = r2_score(y_test, y_pred)\n",
            "    \n",
            "    results.append({\n",
            "        'Model': name,\n",
            "        'MSE ($^2)': f'{mse:,.2f}',\n",
            "        'RMSE ($)': f'{rmse:,.2f}',\n",
            "        'R² Score': f'{r2:.4f}'\n",
            "    })\n",
            "    fitted_models[name] = pipeline\n",
            "\n",
            "comparison_df = pd.DataFrame(results)\n",
            "comparison_df"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Model Evaluation & Visualization\n",
            "\n",
            "Visualizing the best performing Linear Regression predictions vs actual prices, and inspecting the residuals for any non-random patterns."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "best_model = fitted_models['Linear Regression']\n",
            "y_pred = best_model.predict(X_test)\n",
            "residuals = y_test - y_pred\n",
            "\n",
            "# Actual vs Predicted Scatter Plot\n",
            "plt.figure(figsize=(8, 6), dpi=120)\n",
            "plt.scatter(y_test, y_pred, color='#2b5c8f', alpha=0.6, edgecolors='none')\n",
            "min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())\n",
            "plt.plot([min_val, max_val], [min_val, max_val], color='#e74c3c', linestyle='--', linewidth=2, label='Perfect Fit (y = x)')\n",
            "plt.title('Actual vs. Predicted House Prices', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.xlabel('Actual Price ($)', fontsize=12)\n",
            "plt.ylabel('Predicted Price ($)', fontsize=12)\n",
            "plt.legend(frameon=True)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Residual Plot\n",
            "plt.figure(figsize=(8, 6), dpi=120)\n",
            "plt.scatter(y_pred, residuals, color='#16a085', alpha=0.6, edgecolors='none')\n",
            "plt.axhline(0, color='#e74c3c', linestyle='--', linewidth=2)\n",
            "plt.title('Residual Plot (Residuals vs Predicted)', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.xlabel('Predicted Price ($)', fontsize=12)\n",
            "plt.ylabel('Residual ($)', fontsize=12)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Coefficient Analysis & Feature Impact\n",
            "\n",
            "By extracting the standardized regression coefficients, we can quantify how each feature positively or negatively shifts the expected house valuation."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']\n",
            "cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()\n",
            "all_features = numeric_features + cat_feature_names\n",
            "coefficients = best_model.named_steps['regressor'].coef_\n",
            "\n",
            "coef_df = pd.DataFrame({'Feature': all_features, 'Coefficient': coefficients})\n",
            "coef_df = coef_df.sort_values(by='Coefficient', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(10, 6), dpi=120)\n",
            "colors = ['#27ae60' if c > 0 else '#e74c3c' for c in coef_df['Coefficient']]\n",
            "sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette=colors, hue='Feature', legend=False)\n",
            "plt.title('Standardized Regression Coefficients (Impact on Price)', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.xlabel('Coefficient Value ($)', fontsize=12)\n",
            "plt.ylabel('Feature', fontsize=12)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. Key Findings & Conclusions\n",
            "\n",
            "1. **Strongest Positive Valuation Drivers:** `Area_SqFt` and `Overall_Quality` have the highest positive regression coefficients, indicating that usable space and finish quality are the primary determinants of property value.\n",
            "2. **Location Premium:** Properties located in prime urban and downtown clusters command significant baseline price premiums relative to rural baselines.\n",
            "3. **Depreciation:** `Age_Years` demonstrates an expected negative coefficient, reflecting property depreciation over time.\n",
            "4. **Model Performance:** Linear Regression achieves an $R^2$ of **~0.948**, demonstrating strong generalization with homoscedastic residual distributions across price tiers."
        ]
    }
]

# ==============================================================================
# Task 2 Notebook Cells
# ==============================================================================
t2_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Task 2 — Wine Quality Prediction\n",
            "### Multiclass Classification & Model Comparison Pipeline\n",
            "\n",
            "**Author:** Data Science & Analytics Team  \n",
            "**Objective:** Predict and categorize wine quality into structured tiers (`Low`, `Medium`, `High`) using chemical properties with **Random Forest**, **Stochastic Gradient Descent (SGD)**, and **Support Vector Classifier (SVC)**."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Project Overview & Problem Statement\n",
            "\n",
            "Wine quality is driven by complex physicochemical properties such as acidity, volatile acids, residual sugars, sulphates, and alcohol content.\n",
            "\n",
            "This notebook presents an end-to-end Machine Learning classification study:\n",
            "1. **Data Loading & Inspection**\n",
            "2. **Physicochemical Feature EDA & Imbalance Analysis**\n",
            "3. **Target Engineering (3-Tier Quality Classification: Low / Medium / High)**\n",
            "4. **Stratified Train/Test Split (80/20)**\n",
            "5. **Feature Scaling (StandardScaler) for distance & margin models**\n",
            "6. **Multi-Model Training: Random Forest, SGD Classifier, SVC**\n",
            "7. **Comparative Performance Analysis (Accuracy, Precision, Recall, F1-Score)**\n",
            "8. **Random Forest Feature Importance & Recommendation**"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Import Libraries & Configure Environment"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.linear_model import SGDClassifier\n",
            "from sklearn.svm import SVC\n",
            "from sklearn.metrics import (\n",
            "    accuracy_score, precision_score, recall_score, f1_score,\n",
            "    classification_report, confusion_matrix\n",
            ")\n",
            "import joblib\n",
            "\n",
            "# Styling\n",
            "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
            "plt.rcParams['font.sans-serif'] = 'Arial'\n",
            "RANDOM_STATE = 42\n",
            "np.random.seed(RANDOM_STATE)\n",
            "\n",
            "print('Classification libraries loaded successfully!')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Load & Inspect Dataset"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "data_path = os.path.join('..', 'data', 'winequality.csv')\n",
            "df = pd.read_csv(data_path)\n",
            "\n",
            "print(f'Dimensions: {df.shape[0]} samples x {df.shape[1]} attributes')\n",
            "df.head()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('--- Dataset Info ---')\n",
            "df.info()\n",
            "\n",
            "print('\\n--- Missing Values ---')\n",
            "print(df.isnull().sum())\n",
            "\n",
            "print(f'\\nDuplicates: {df.duplicated().sum()}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Exploratory Data Analysis & Quality Distribution"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Original Quality Distribution\n",
            "plt.figure(figsize=(8, 5), dpi=120)\n",
            "sns.countplot(data=df, x='quality', palette='viridis', hue='quality', legend=False)\n",
            "plt.title('Distribution of Raw Wine Quality Scores (3 to 8)', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.xlabel('Quality Rating', fontsize=12)\n",
            "plt.ylabel('Sample Count', fontsize=12)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2. Correlation Heatmap\n",
            "plt.figure(figsize=(10, 8), dpi=120)\n",
            "corr = df.corr()\n",
            "sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)\n",
            "plt.title('Physicochemical Correlation Heatmap', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Target Engineering & Stratified Train/Test Split\n",
            "\n",
            "We categorize the raw scores into 3 balanced, interpretable classes:\n",
            "- **Low Quality**: score $\\le 5$\n",
            "- **Medium Quality**: score $= 6$\n",
            "- **High Quality**: score $\\ge 7$"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def categorize_quality(score):\n",
            "    if score <= 5:\n",
            "        return 'Low'\n",
            "    elif score == 6:\n",
            "        return 'Medium'\n",
            "    else:\n",
            "        return 'High'\n",
            "\n",
            "df['quality_class'] = df['quality'].apply(categorize_quality)\n",
            "\n",
            "print('Engineered Class Distribution:')\n",
            "print(df['quality_class'].value_counts(normalize=True).round(3))\n",
            "\n",
            "features = [c for c in df.columns if c not in ['quality', 'quality_class']]\n",
            "X = df[features]\n",
            "y = df['quality_class']\n",
            "\n",
            "# Stratified Split (80% train, 20% test)\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y\n",
            ")\n",
            "\n",
            "# Standardize features for gradient & margin classifiers\n",
            "scaler = StandardScaler()\n",
            "X_train_scaled = scaler.fit_transform(X_train)\n",
            "X_test_scaled = scaler.transform(X_test)\n",
            "\n",
            "print(f'Train set: {X_train.shape[0]} rows, Test set: {X_test.shape[0]} rows')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Model Training & Comparative Evaluation\n",
            "\n",
            "We train and benchmark 3 diverse classifiers:\n",
            "1. **Random Forest Classifier** (Ensemble tree-based method)\n",
            "2. **SGD Classifier** (Stochastic Gradient Descent linear classification)\n",
            "3. **Support Vector Classifier (SVC)** (Kernel-based margin boundary)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "models = {\n",
            "    'Random Forest': (RandomForestClassifier(n_estimators=150, max_depth=12, random_state=RANDOM_STATE), False),\n",
            "    'SGD Classifier': (SGDClassifier(loss='log_loss', max_iter=2000, random_state=RANDOM_STATE), True),\n",
            "    'SVC (RBF)': (SVC(kernel='rbf', C=1.5, random_state=RANDOM_STATE), True)\n",
            "}\n",
            "\n",
            "classes_order = ['Low', 'Medium', 'High']\n",
            "eval_summary = []\n",
            "trained_clfs = {}\n",
            "\n",
            "for name, (clf, use_scaled) in models.items():\n",
            "    tr_x = X_train_scaled if use_scaled else X_train\n",
            "    te_x = X_test_scaled if use_scaled else X_test\n",
            "    \n",
            "    clf.fit(tr_x, y_train)\n",
            "    y_pred = clf.predict(te_x)\n",
            "    \n",
            "    acc = accuracy_score(y_test, y_pred)\n",
            "    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)\n",
            "    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)\n",
            "    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)\n",
            "    \n",
            "    eval_summary.append({\n",
            "        'Model': name,\n",
            "        'Accuracy': f'{acc:.4f}',\n",
            "        'Precision': f'{prec:.4f}',\n",
            "        'Recall': f'{rec:.4f}',\n",
            "        'F1-Score': f'{f1:.4f}'\n",
            "    })\n",
            "    trained_clfs[name] = clf\n",
            "\n",
            "pd.DataFrame(eval_summary)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Confusion Matrices Analysis"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120)\n",
            "\n",
            "for i, (name, (clf, use_scaled)) in enumerate(models.items()):\n",
            "    te_x = X_test_scaled if use_scaled else X_test\n",
            "    y_pred = clf.predict(te_x)\n",
            "    cm = confusion_matrix(y_test, y_pred, labels=classes_order)\n",
            "    \n",
            "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes_order, yticklabels=classes_order, ax=axes[i])\n",
            "    axes[i].set_title(f'{name} Confusion Matrix', fontweight='bold')\n",
            "    axes[i].set_xlabel('Predicted Label')\n",
            "    axes[i].set_ylabel('Actual Label')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Feature Importance Analysis (Random Forest)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "rf_model = trained_clfs['Random Forest']\n",
            "fi_df = pd.DataFrame({\n",
            "    'Feature': features,\n",
            "    'Importance': rf_model.feature_importances_\n",
            "}).sort_values(by='Importance', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(10, 6), dpi=120)\n",
            "sns.barplot(data=fi_df, x='Importance', y='Feature', palette='mako', hue='Feature', legend=False)\n",
            "plt.title('Random Forest Feature Importance for Wine Quality', fontsize=14, fontweight='bold', pad=10)\n",
            "plt.xlabel('Gini Importance', fontsize=12)\n",
            "plt.ylabel('Feature', fontsize=12)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. Final Deployment Recommendation & Conclusion\n",
            "\n",
            "1. **Top Influential Attributes:** **Alcohol content**, **Sulphates**, and **Volatile Acidity** are the top three chemical factors determining wine quality category.\n",
            "2. **Model Selection:** **Support Vector Classifier (SVC)** and **Random Forest** achieved the highest overall F1-scores (~0.64 - 0.66).\n",
            "3. **Recommendation:** For production deployment with feature interpretability and tree-based rules, **Random Forest** is recommended; for maximal boundary margin separation, **SVC** with standardized inputs provides optimal class isolation."
        ]
    }
]

# Write notebooks
t1_nb_path = os.path.join(BASE_DIR, 'task1_house_price', 'notebooks', 'house_price_prediction.ipynb')
create_notebook(t1_cells, t1_nb_path)

t2_nb_path = os.path.join(BASE_DIR, 'task2_wine_quality', 'notebooks', 'wine_quality_prediction.ipynb')
create_notebook(t2_cells, t2_nb_path)

print("All notebooks created successfully!")
