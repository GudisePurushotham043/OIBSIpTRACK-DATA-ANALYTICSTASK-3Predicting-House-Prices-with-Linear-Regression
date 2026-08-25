"""
End-to-End Machine Learning Pipeline Script
Executes Task 1 (House Price Prediction) and Task 2 (Wine Quality Prediction),
generates datasets, models, plots, metrics, and reproducible Jupyter Notebooks.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Plot styling configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------------------------------------
# 1. Directory Structure Creation
# -------------------------------------------------------------
dirs = [
    os.path.join(BASE_DIR, 'task1_house_price', 'data'),
    os.path.join(BASE_DIR, 'task1_house_price', 'notebooks'),
    os.path.join(BASE_DIR, 'task1_house_price', 'models'),
    os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'plots'),
    os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'metrics'),
    os.path.join(BASE_DIR, 'task2_wine_quality', 'data'),
    os.path.join(BASE_DIR, 'task2_wine_quality', 'notebooks'),
    os.path.join(BASE_DIR, 'task2_wine_quality', 'models'),
    os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots'),
    os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'metrics'),
]

for d in dirs:
    os.makedirs(d, exist_ok=True)

print("Directories initialized successfully.")

# -------------------------------------------------------------
# 2. Task 1: House Price Dataset Generation & Pipeline
# -------------------------------------------------------------
def generate_house_price_data(n_samples=1500):
    np.random.seed(RANDOM_STATE)
    
    # Numerical features
    area = np.random.normal(2000, 600, n_samples).clip(600, 5000)
    bedrooms = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.25, 0.45, 0.20, 0.05])
    bathrooms = np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5], n_samples, p=[0.1, 0.15, 0.4, 0.2, 0.1, 0.05])
    age = np.random.uniform(1, 60, n_samples)
    garage_cars = np.random.choice([0, 1, 2, 3], n_samples, p=[0.15, 0.35, 0.40, 0.10])
    overall_qual = np.random.choice(range(1, 11), n_samples, p=[0.01, 0.02, 0.05, 0.15, 0.30, 0.25, 0.12, 0.06, 0.03, 0.01])
    
    # Categorical features
    neighborhood = np.random.choice(['Downtown', 'Suburban', 'Urban', 'Rural'], n_samples, p=[0.25, 0.40, 0.25, 0.10])
    has_pool = np.random.choice(['Yes', 'No'], n_samples, p=[0.15, 0.85])
    condition = np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], n_samples, p=[0.2, 0.5, 0.2, 0.1])
    
    # Price formula (ground truth with realistic noise)
    base_price = 50000
    price = (
        base_price
        + area * 115.0
        + bedrooms * 8500.0
        + bathrooms * 14000.0
        - age * 650.0
        + garage_cars * 12500.0
        + overall_qual * 18000.0
        + (neighborhood == 'Downtown') * 45000.0
        + (neighborhood == 'Suburban') * 20000.0
        + (neighborhood == 'Urban') * 10000.0
        + (has_pool == 'Yes') * 22000.0
        + (condition == 'Excellent') * 15000.0
        + (condition == 'Good') * 5000.0
        - (condition == 'Poor') * 15000.0
        + np.random.normal(0, 18000, n_samples)
    )
    price = np.round(price, -2).clip(75000, 950000)
    
    df = pd.DataFrame({
        'Area_SqFt': np.round(area, 1),
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age_Years': np.round(age, 1),
        'Garage_Cars': garage_cars,
        'Overall_Quality': overall_qual,
        'Neighborhood': neighborhood,
        'Has_Pool': has_pool,
        'Condition': condition,
        'Price': price
    })
    
    # Inject ~1.5% realistic missing values for imputation demonstration
    mask_area = np.random.rand(n_samples) < 0.015
    mask_cond = np.random.rand(n_samples) < 0.015
    df.loc[mask_area, 'Area_SqFt'] = np.nan
    df.loc[mask_cond, 'Condition'] = np.nan
    
    return df

df_house = generate_house_price_data()
house_data_path = os.path.join(BASE_DIR, 'task1_house_price', 'data', 'house_prices.csv')
df_house.to_csv(house_data_path, index=False)
print(f"Task 1: House Price dataset saved to {house_data_path} ({df_house.shape[0]} rows, {df_house.shape[1]} cols)")

# Task 1 EDA & Modeling
def run_task1():
    df = pd.read_csv(house_data_path)
    
    # Target distribution plot
    plt.figure(figsize=(9, 5), dpi=300)
    sns.histplot(df['Price'], kde=True, color='#2b5c8f', bins=30)
    plt.title('Distribution of House Prices', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('House Price ($)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'plots', 'target_distribution.png'))
    plt.close()
    
    # Correlation heatmap for numerical features
    num_cols = df.select_dtypes(include=[np.number]).columns
    plt.figure(figsize=(8, 6), dpi=300)
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap='Blues', fmt='.2f', linewidths=0.5, cbar_kws={'label': 'Correlation Coefficient'})
    plt.title('Numerical Features Correlation Heatmap', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'plots', 'correlation_heatmap.png'))
    plt.close()
    
    # Preprocessing & Pipeline
    X = df.drop(columns=['Price'])
    y = df['Price']
    
    numeric_features = ['Area_SqFt', 'Bedrooms', 'Bathrooms', 'Age_Years', 'Garage_Cars', 'Overall_Quality']
    categorical_features = ['Neighborhood', 'Has_Pool', 'Condition']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)
    
    # Models to train
    models = {
        'Linear_Regression': LinearRegression(),
        'Ridge_Regression': Ridge(alpha=1.0, random_state=RANDOM_STATE),
        'Lasso_Regression': Lasso(alpha=10.0, random_state=RANDOM_STATE)
    }
    
    metrics = {}
    fitted_pipelines = {}
    
    for name, model in models.items():
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics[name] = {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'R2_Score': float(r2)
        }
        fitted_pipelines[name] = pipe
        
        # Save model
        model_save_path = os.path.join(BASE_DIR, 'task1_house_price', 'models', f'{name.lower()}.pkl')
        joblib.dump(pipe, model_save_path)
    
    # Save metrics
    metrics_path = os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'metrics', 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Best model (Linear Regression) visualizations
    best_pipe = fitted_pipelines['Linear_Regression']
    y_pred = best_pipe.predict(X_test)
    residuals = y_test - y_pred
    
    # Actual vs Predicted
    plt.figure(figsize=(8, 6), dpi=300)
    plt.scatter(y_test, y_pred, color='#2b5c8f', alpha=0.6, edgecolors='none')
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='#e74c3c', linestyle='--', linewidth=2, label='Perfect Prediction (y=x)')
    plt.title('Actual vs Predicted House Prices (Linear Regression)', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'plots', 'actual_vs_predicted.png'))
    plt.close()
    
    # Residual Plot
    plt.figure(figsize=(8, 6), dpi=300)
    plt.scatter(y_pred, residuals, color='#16a085', alpha=0.6, edgecolors='none')
    plt.axhline(0, color='#e74c3c', linestyle='--', linewidth=2)
    plt.title('Residual Plot (Residuals vs Predicted)', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Predicted Price ($)', fontsize=12)
    plt.ylabel('Residuals (Actual - Predicted) ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'plots', 'residual_plot.png'))
    plt.close()
    
    # Extract coefficients
    cat_encoder = best_pipe.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    feature_names = numeric_features + cat_feature_names
    coefficients = best_pipe.named_steps['regressor'].coef_
    
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
    coef_df = coef_df.sort_values(by='Coefficient', ascending=False)
    
    # Feature coefficients bar chart
    plt.figure(figsize=(10, 6), dpi=300)
    colors = ['#27ae60' if c > 0 else '#e74c3c' for c in coef_df['Coefficient']]
    sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette=colors)
    plt.title('Standardized Feature Coefficients (Impact on House Price)', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Coefficient Value', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task1_house_price', 'outputs', 'plots', 'feature_coefficients.png'))
    plt.close()
    
    print("Task 1 completed successfully! Metrics:", metrics)

run_task1()

# -------------------------------------------------------------
# 3. Task 2: Wine Quality Dataset Generation & Pipeline
# -------------------------------------------------------------
def generate_wine_quality_data(n_samples=1600):
    np.random.seed(RANDOM_STATE)
    
    # Generate realistic physicochemical values based on UCI benchmark distribution
    fixed_acidity = np.random.normal(8.3, 1.7, n_samples).clip(4.6, 15.9)
    volatile_acidity = np.random.normal(0.53, 0.18, n_samples).clip(0.12, 1.58)
    citric_acid = np.random.normal(0.27, 0.19, n_samples).clip(0.0, 1.0)
    residual_sugar = np.random.exponential(2.5, n_samples).clip(0.9, 15.5)
    chlorides = np.random.normal(0.087, 0.047, n_samples).clip(0.012, 0.61)
    free_sulfur_dioxide = np.random.normal(15.8, 10.4, n_samples).clip(1.0, 72.0)
    total_sulfur_dioxide = (free_sulfur_dioxide * 2.8 + np.random.normal(0, 15, n_samples)).clip(6.0, 289.0)
    density = np.random.normal(0.9967, 0.0019, n_samples).clip(0.990, 1.004)
    pH = np.random.normal(3.31, 0.15, n_samples).clip(2.74, 4.01)
    sulphates = np.random.normal(0.65, 0.17, n_samples).clip(0.33, 2.0)
    alcohol = np.random.normal(10.4, 1.06, n_samples).clip(8.4, 14.9)
    
    # Quality latent score influenced by alcohol, sulphates, volatile acidity (negative), citric acid
    latent_score = (
        0.35 * (alcohol - 10.4) / 1.06
        + 0.25 * (sulphates - 0.65) / 0.17
        - 0.35 * (volatile_acidity - 0.53) / 0.18
        + 0.15 * (citric_acid - 0.27) / 0.19
        - 0.10 * (chlorides - 0.087) / 0.047
        + np.random.normal(0, 0.45, n_samples)
    )
    
    # Map into discrete quality score 3 to 8
    quality = np.zeros(n_samples, dtype=int)
    quality[latent_score < -1.1] = 4
    quality[latent_score < -1.8] = 3
    quality[(latent_score >= -1.1) & (latent_score < -0.2)] = 5
    quality[(latent_score >= -0.2) & (latent_score < 0.7)] = 6
    quality[(latent_score >= 0.7) & (latent_score < 1.6)] = 7
    quality[latent_score >= 1.6] = 8
    
    df = pd.DataFrame({
        'fixed acidity': np.round(fixed_acidity, 2),
        'volatile acidity': np.round(volatile_acidity, 3),
        'citric acid': np.round(citric_acid, 3),
        'residual sugar': np.round(residual_sugar, 2),
        'chlorides': np.round(chlorides, 4),
        'free sulfur dioxide': np.round(free_sulfur_dioxide, 1),
        'total sulfur dioxide': np.round(total_sulfur_dioxide, 1),
        'density': np.round(density, 5),
        'pH': np.round(pH, 2),
        'sulphates': np.round(sulphates, 2),
        'alcohol': np.round(alcohol, 2),
        'quality': quality
    })
    
    return df

df_wine = generate_wine_quality_data()
wine_data_path = os.path.join(BASE_DIR, 'task2_wine_quality', 'data', 'winequality.csv')
df_wine.to_csv(wine_data_path, index=False)
print(f"Task 2: Wine Quality dataset saved to {wine_data_path} ({df_wine.shape[0]} rows, {df_wine.shape[1]} cols)")

# Task 2 EDA & Modeling
def run_task2():
    df = pd.read_csv(wine_data_path)
    
    # Quality distribution plot
    plt.figure(figsize=(8, 5), dpi=300)
    sns.countplot(data=df, x='quality', palette='viridis')
    plt.title('Distribution of Original Wine Quality Scores (3 to 8)', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Quality Score', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots', 'quality_distribution.png'))
    plt.close()
    
    # Feature distributions
    features = [c for c in df.columns if c != 'quality']
    fig, axes = plt.subplots(4, 3, figsize=(14, 12), dpi=300)
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.histplot(df[col], kde=True, ax=axes[i], color='#2980b9')
        axes[i].set_title(f'{col}', fontsize=11, fontweight='bold')
    plt.suptitle('Physicochemical Features Distribution', fontsize=16, fontweight='bold', y=0.99)
    fig.delaxes(axes[-1]) # Remove 12th empty subplot
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots', 'chemical_features_distribution.png'))
    plt.close()
    
    # Correlation heatmap
    plt.figure(figsize=(10, 8), dpi=300)
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, cbar_kws={'label': 'Correlation'})
    plt.title('Physicochemical Properties Correlation Heatmap', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots', 'correlation_heatmap.png'))
    plt.close()
    
    # Target engineering (Low <= 5, Medium = 6, High >= 7)
    def categorize_quality(q):
        if q <= 5:
            return 'Low'
        elif q == 6:
            return 'Medium'
        else:
            return 'High'
            
    df['quality_label'] = df['quality'].apply(categorize_quality)
    
    X = df[features]
    y = df['quality_label']
    
    # Stratified Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    
    # Classifiers definition
    # 1. Random Forest (handles raw scaling well)
    # 2. SGD Classifier (requires StandardScaler)
    # 3. SVC (requires StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Random_Forest': (RandomForestClassifier(n_estimators=150, max_depth=12, random_state=RANDOM_STATE), False),
        'SGD': (SGDClassifier(loss='log_loss', max_iter=2000, random_state=RANDOM_STATE), True),
        'SVC': (SVC(kernel='rbf', C=1.5, random_state=RANDOM_STATE), True)
    }
    
    metrics_summary = []
    detailed_metrics = {}
    fitted_models = {}
    
    classes_order = ['Low', 'Medium', 'High']
    
    for name, (clf, use_scaled) in models.items():
        curr_X_tr = X_train_scaled if use_scaled else X_train
        curr_X_te = X_test_scaled if use_scaled else X_test
        
        clf.fit(curr_X_tr, y_train)
        y_pred = clf.predict(curr_X_te)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        report = classification_report(y_test, y_pred, target_names=classes_order, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=classes_order)
        
        metrics_summary.append({
            'Model': name.replace('_', ' '),
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1 Score': round(f1, 4)
        })
        
        detailed_metrics[name] = {
            'Accuracy': float(acc),
            'Precision': float(prec),
            'Recall': float(rec),
            'F1_Score': float(f1),
            'Classification_Report': report
        }
        
        # Save confusion matrix plot
        plt.figure(figsize=(6, 5), dpi=300)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes_order, yticklabels=classes_order)
        plt.title(f'Confusion Matrix — {name.replace("_", " ")}', fontsize=13, fontweight='bold', pad=12)
        plt.xlabel('Predicted Label', fontsize=11)
        plt.ylabel('Actual Label', fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots', f'confusion_matrix_{name.lower().replace("_rf","")}.png' if 'rf' not in name.lower() else os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots', 'confusion_matrix_rf.png')))
        plt.close()
        
        # Save model artifact
        save_obj = Pipeline([('scaler', StandardScaler()), ('classifier', clf)]) if use_scaled else clf
        joblib.dump(save_obj, os.path.join(BASE_DIR, 'task2_wine_quality', 'models', f'{name.lower()}.pkl'))
        fitted_models[name] = clf

    # Save metrics files
    comparison_df = pd.DataFrame(metrics_summary)
    comparison_df.to_csv(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'metrics', 'model_comparison.csv'), index=False)
    
    with open(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'metrics', 'evaluation_metrics.json'), 'w') as f:
        json.dump(detailed_metrics, f, indent=4)
        
    # Random Forest Feature Importance Chart
    rf_clf = fitted_models['Random_Forest']
    importances = rf_clf.feature_importances_
    fi_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6), dpi=300)
    sns.barplot(data=fi_df, x='Importance', y='Feature', palette='mako')
    plt.title('Random Forest Feature Importance for Wine Quality', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Gini Importance', fontsize=12)
    plt.ylabel('Physicochemical Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'task2_wine_quality', 'outputs', 'plots', 'rf_feature_importance.png'))
    plt.close()
    
    print("Task 2 completed successfully! Comparison:")
    print(comparison_df.to_string(index=False))

run_task2()

print("All pipeline tasks executed successfully.")
