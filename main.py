import sys
from pathlib import Path
from data_load import load_heart_data, explore_data, get_feature_groups
from model_train import train_model, get_feature_names_after_preprocessing
from interpret import (
    analyze_feature_importance, 
    create_pdp_ice_plots, 
    create_correlation_analysis
)
from evaluate import evaluate_model, generate_stakeholder_insights


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")



def main():
    """Run complete interpretability analysis pipeline."""
        
    # Step 1: Load and explore data
    print_header("STEP 1: DATA LOADING AND EXPLORATION")
    df = load_heart_data()
    explore_data(df)
    
    # Step 2: Train model with proper pipeline
    print_header("STEP 2: MODEL TRAINING WITH PREPROCESSING PIPELINE")
    model_pipeline, X_train, X_test, y_train, y_test = train_model(df, random_state=42)
    
    # Step 3: Evaluate model
    print_header("STEP 3: MODEL EVALUATION")
    y_pred_test, y_proba_test = evaluate_model(
        model_pipeline, X_train, X_test, y_train, y_test
    )
    
    # Step 4: Interpretability analysis
    print_header("STEP 4: INTERPRETABILITY ANALYSIS")
    
    # Get feature names
    numerical_features, categorical_features, target = get_feature_groups(df)
    feature_names = get_feature_names_after_preprocessing(
        model_pipeline, numerical_features, categorical_features
    )
    
    # Feature importance
    print("\n--- Feature Importance Analysis ---")
    perm_importance_df = analyze_feature_importance(
        model_pipeline, X_test, y_test, feature_names
    )
    
    # PDP and ICE
    print("\n--- Partial Dependence and ICE Analysis ---")
    create_pdp_ice_plots(model_pipeline, X_train, feature_names)
    
    # Correlation analysis
    print("\n--- Feature Correlation Analysis ---")
    create_correlation_analysis(df)
    
    # Step 5: Generate stakeholder insights
    print_header("STEP 5: STAKEHOLDER-READY INSIGHTS")
    generate_stakeholder_insights(y_test, y_pred_test, y_proba_test)
        
    
    # Step 6: Summary
    print_header("ANALYSIS COMPLETE")
    print("All figures saved to: figures/")
    print("Model saved to: model_pipeline.pkl")
    print("\nGenerated artifacts:")
    print("  • Feature importance plots (model-specific and permutation)")
    print("  • Partial dependence plots (1D and 2D)")
    print("  • ICE plots showing patient heterogeneity")
    print("  • Correlation matrix")
    print("  • Confusion matrix")
    print("  • ROC curve")
    print("  • Calibration curve")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)