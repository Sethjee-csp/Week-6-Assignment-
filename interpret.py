"""
Model interpretability analysis using feature importance, PDP, and ICE plots.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import joblib
from pathlib import Path
from data_load import load_heart_data, get_feature_groups
from model_train import train_model


def analyze_feature_importance(model_pipeline, X_test, y_test, feature_names, save_path='figures'):
    """
    Analyze feature importance using both model-specific and permutation methods.
    
    Args:
        model_pipeline: Trained pipeline
        X_test: Test features
        y_test: Test target
        feature_names: List of feature names
        save_path: Directory to save figures
    """
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Model-specific feature importance (for tree-based models)
    print("\n=== Feature Importance Analysis ===")
    classifier = model_pipeline.named_steps['classifier']
    
    if hasattr(classifier, 'feature_importances_'):
        model_importance = classifier.feature_importances_
        
        # Create dataframe for better visualization
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model_importance
        }).sort_values('Importance', ascending=False)
        
        print("\nModel-specific Feature Importance (Top 10):")
        print(importance_df.head(10))
        
        # Plot model-specific importance
        plt.figure(figsize=(10, 6))
        top_n = 15
        importance_df.head(top_n).plot(x='Feature', y='Importance', kind='barh', 
                                        legend=False, color='steelblue')
        plt.xlabel('Feature Importance (Gini/Impurity-based)')
        plt.ylabel('Feature')
        plt.title('Model-Specific Feature Importance (Top 15)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'{save_path}/feature_importance_model.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}/feature_importance_model.png")
    
    # Permutation importance (model-agnostic, more reliable)
    print("\nCalculating permutation importance on test set...")
    perm_importance = permutation_importance(
        model_pipeline, X_test, y_test,
        n_repeats=10,
        random_state=42,
        scoring='roc_auc'
    )
    
    # Create dataframe
    perm_importance_df = pd.DataFrame({
        'Feature': X_test.columns,
        'Importance_Mean': perm_importance.importances_mean,
        'Importance_Std': perm_importance.importances_std
    }).sort_values('Importance_Mean', ascending=False)
    
    print("\nPermutation Feature Importance (Top 10):")
    print(perm_importance_df.head(10))
    
    # Plot permutation importance with error bars
    plt.figure(figsize=(10, 6))
    top_n = 15
    top_features = perm_importance_df.head(top_n)
    plt.barh(range(len(top_features)), top_features['Importance_Mean'], 
             xerr=top_features['Importance_Std'], color='coral', alpha=0.8)
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Permutation Importance (ROC-AUC decrease)')
    plt.ylabel('Feature')
    plt.title('Permutation Feature Importance (Top 15) - Model-Agnostic')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{save_path}/feature_importance_permutation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/feature_importance_permutation.png")
    
    return perm_importance_df


def create_pdp_ice_plots(model_pipeline, X_train, feature_names, save_path='figures'):
    """
    Create Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE) plots.
    
    Args:
        model_pipeline: Trained pipeline
        X_train: Training features (used for PDP computation)
        feature_names: List of clinically meaningful features to plot
        save_path: Directory to save figures
    """
    print("\n=== Partial Dependence Plot Analysis ===")
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Select clinically meaningful features for PDP
    # These should be the original feature names before one-hot encoding
    features_to_plot = ['Age', 'Oldpeak', 'MaxHR']
    
    print(f"\nGenerating PDP plots for features: {features_to_plot}")
    
    # Create PDP for multiple features
    fig, ax = plt.subplots(figsize=(15, 4))
    display = PartialDependenceDisplay.from_estimator(
        model_pipeline,
        X_train,
        features=features_to_plot,
        kind='average',
        grid_resolution=50,
        ax=ax
    )
    plt.suptitle('Partial Dependence Plots - Average Effect on Heart Disease Prediction', 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_path}/pdp_multiple_features.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/pdp_multiple_features.png")
    
    # Create PDP with ICE plots for individual features to show heterogeneity
    print("\nGenerating PDP with ICE overlays...")
    
    for feature in features_to_plot[:2]:  # Age and Oldpeak
        fig, ax = plt.subplots(figsize=(10, 6))
        display = PartialDependenceDisplay.from_estimator(
            model_pipeline,
            X_train,
            features=[feature],
            kind='both',  # Shows both average (PDP) and individual (ICE) lines
            grid_resolution=50,
            ice_lines_kw={'alpha': 0.1, 'linewidth': 0.5},
            pd_line_kw={'color': 'red', 'linewidth': 3},
            ax=ax
        )
        plt.suptitle(f'Partial Dependence (red) with ICE curves (blue) for {feature}', 
                     fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{save_path}/pdp_ice_{feature.lower()}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}/pdp_ice_{feature.lower()}.png")
    
    # Create 2D PDP for feature interactions
    print("\nGenerating 2D PDP for feature interactions...")
    fig, ax = plt.subplots(figsize=(10, 8))
    display = PartialDependenceDisplay.from_estimator(
        model_pipeline,
        X_train,
        features=[(0, 2)],  # Age and MaxHR interaction
        kind='average',
        grid_resolution=30,
        ax=ax
    )
    plt.suptitle('2D Partial Dependence: Age × MaxHR Interaction', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_path}/pdp_2d_interaction.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/pdp_2d_interaction.png")
    
    

def create_correlation_analysis(df, save_path='figures'):
    """
    Analyze feature correlations to identify potential issues with PDP interpretation.
    
    Args:
        df: Input dataframe
        save_path: Directory to save figures
    """
    print("\n=== Feature Correlation Analysis ===")
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Select numerical features for correlation
    numerical_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak', 'HeartDisease']
    corr_matrix = df[numerical_features].corr()
    
    # Plot correlation heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    plt.colorbar(label='Correlation Coefficient')
    plt.xticks(range(len(numerical_features)), numerical_features, rotation=45, ha='right')
    plt.yticks(range(len(numerical_features)), numerical_features)
    
    # Add correlation values
    for i in range(len(numerical_features)):
        for j in range(len(numerical_features)):
            plt.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                    ha='center', va='center',
                    color='white' if abs(corr_matrix.iloc[i, j]) > 0.5 else 'black')
    
    plt.title('Feature Correlation Matrix - PDP Interpretation Caveat')
    plt.tight_layout()
    plt.savefig(f'{save_path}/correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/correlation_matrix.png")


if __name__ == "__main__":
    # Load data
    df = load_heart_data()
    
    # Train or load model
    try:
        model_pipeline = joblib.load('model_pipeline.pkl')
        print("Loaded existing model pipeline")
        
        # Recreate train/test split with same random state
        numerical_features, categorical_features, target = get_feature_groups(df)
        X = df[numerical_features + categorical_features]
        y = df[target]
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except FileNotFoundError:
        print("Training new model...")
        model_pipeline, X_train, X_test, y_train, y_test = train_model(df)
    
    # Get feature names
    numerical_features, categorical_features, target = get_feature_groups(df)
    from model_train import get_feature_names_after_preprocessing
    feature_names = get_feature_names_after_preprocessing(
        model_pipeline, numerical_features, categorical_features
    )
    
    # Run interpretability analyses
    print("\n" + "="*60)
    print("INTERPRETABILITY ANALYSIS")
    print("="*60)
    
    # 1. Feature importance
    perm_importance_df = analyze_feature_importance(
        model_pipeline, X_test, y_test, feature_names
    )
    
    # 2. PDP and ICE plots
    create_pdp_ice_plots(model_pipeline, X_train, feature_names)
    
    # 3. Correlation analysis
    create_correlation_analysis(df)
    
    print("\n" + "="*60)
    print("INTERPRETABILITY ANALYSIS COMPLETE")
    print("="*60)
