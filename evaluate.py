"""
Model evaluation with comprehensive metrics and calibration analysis.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.calibration import calibration_curve
import joblib
from pathlib import Path
from data_load import load_heart_data, get_feature_groups
from model_train import train_model


def evaluate_model(model_pipeline, X_train, X_test, y_train, y_test, save_path='figures'):
    """
    Comprehensive model evaluation with technical metrics.
    
    Args:
        model_pipeline: Trained pipeline
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        save_path: Directory to save figures
    """
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Make predictions
    y_pred_train = model_pipeline.predict(X_train)
    y_pred_test = model_pipeline.predict(X_test)
    y_proba_train = model_pipeline.predict_proba(X_train)[:, 1]
    y_proba_test = model_pipeline.predict_proba(X_test)[:, 1]
    
    # Calculate metrics for both train and test
    print("\n=== Training Set Performance ===")
    print_metrics(y_train, y_pred_train, y_proba_train)
    
    print("\n=== Test Set Performance ===")
    print_metrics(y_test, y_pred_test, y_proba_test)
    
    # Check for overfitting
    train_auc = roc_auc_score(y_train, y_proba_train)
    test_auc = roc_auc_score(y_test, y_proba_test)
    print(f"\n=== Overfitting Check ===")
    print(f"Training AUC: {train_auc:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    print(f"AUC Difference: {train_auc - test_auc:.4f}")
    if train_auc - test_auc > 0.05:
        print("⚠ Warning: Potential overfitting detected (AUC difference > 0.05)")
    else:
        print("✓ Model generalization appears good")
    
    # Confusion Matrix
    print("\n=== Confusion Matrix (Test Set) ===")
    cm = confusion_matrix(y_test, y_pred_test)
    print(cm)
    print(f"\nTrue Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")
    
    # Plot confusion matrix
    plot_confusion_matrix(cm, save_path)
    
    # ROC Curve
    plot_roc_curve(y_test, y_proba_test, save_path)
    
    # Calibration analysis
    analyze_calibration(y_test, y_proba_test, save_path)
    
    # Clinical interpretation
    print("\n=== Clinical Interpretation ===")
    print(f"Sensitivity (Recall): {recall_score(y_test, y_pred_test):.3f}")
    print("  → Ability to correctly identify patients WITH heart disease")
    print(f"Specificity: {cm[0,0]/(cm[0,0]+cm[0,1]):.3f}")
    print("  → Ability to correctly identify patients WITHOUT heart disease")
    print(f"PPV (Precision): {precision_score(y_test, y_pred_test):.3f}")
    print("  → When model predicts disease, probability it's correct")
    
    return y_pred_test, y_proba_test


def print_metrics(y_true, y_pred, y_proba):
    """Print classification metrics."""
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision (macro): {precision_score(y_true, y_pred, average='macro'):.4f}")
    print(f"Recall (macro): {recall_score(y_true, y_pred, average='macro'):.4f}")
    print(f"F1-Score (macro): {f1_score(y_true, y_pred, average='macro'):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")


def plot_confusion_matrix(cm, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix - Test Set')
    plt.colorbar()
    
    classes = ['No Disease (0)', 'Disease (1)']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=20)
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{save_path}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/confusion_matrix.png")


def plot_roc_curve(y_test, y_proba_test, save_path):
    """Plot and save ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_test, y_proba_test)
    auc = roc_auc_score(y_test, y_proba_test)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/roc_curve.png")


def analyze_calibration(y_test, y_proba_test, save_path):
    """Analyze and plot probability calibration."""
    print("\n=== Calibration Analysis ===")
    
    # Calculate calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_test, y_proba_test, n_bins=10, strategy='uniform'
    )
    
    # Plot calibration curve
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curve - Reliability Diagram')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}/calibration_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}/calibration_curve.png")
    
    # Calculate calibration metrics
    calibration_error = np.abs(fraction_of_positives - mean_predicted_value).mean()
    print(f"Mean Calibration Error: {calibration_error:.4f}")
    
    if calibration_error < 0.05:
        print(" Model probabilities are well-calibrated")
    elif calibration_error < 0.10:
        print(" Model probabilities show moderate miscalibration")
    else:
        print(" Model probabilities are poorly calibrated")
        print("  Consider using CalibratedClassifierCV for improved probability estimates")


def generate_stakeholder_insights(y_test, y_pred_test, y_proba_test):
    """
    Generate clinician-friendly insights.
    """
    print("\n" + "="*60)
    print("STAKEHOLDER-READY INSIGHTS")
    print("="*60)
    
    cm = confusion_matrix(y_test, y_pred_test)
    
    insights = {
        'Total Patients': len(y_test),
        'Actual Disease Cases': y_test.sum(),
        'Predicted Disease Cases': y_pred_test.sum(),
        'Correctly Identified (True Positives)': cm[1,1],
        'Missed Cases (False Negatives)': cm[1,0],
        'False Alarms (False Positives)': cm[0,1],
        'Sensitivity': recall_score(y_test, y_pred_test),
        'Specificity': cm[0,0]/(cm[0,0]+cm[0,1]),
        'PPV': precision_score(y_test, y_pred_test)
    }
    
    print("\n=== Key Clinical Metrics ===")
    for key, value in insights.items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")
    
    print("\n=== Clinical Action Points ===")
    print("1. Model catches {:.1%} of heart disease cases (Sensitivity)".format(insights['Sensitivity']))
    print("2. When model predicts disease, it's correct {:.1%} of the time (PPV)".format(insights['PPV']))


if __name__ == "__main__":
    # Load data
    df = load_heart_data()
    
    # Train or load model
    try:
        model_pipeline = joblib.load('model_pipeline.pkl')
        print("Loaded existing model pipeline")
        
        # Recreate train/test split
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
    
    # Evaluate model
    y_pred_test, y_proba_test = evaluate_model(
        model_pipeline, X_train, X_test, y_train, y_test
    )
    
    # Generate stakeholder insights
    generate_stakeholder_insights(y_test, y_pred_test, y_proba_test)
