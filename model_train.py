"""
Model training with proper preprocessing pipeline to prevent data leakage.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
from data_load import load_heart_data, get_feature_groups


def create_preprocessing_pipeline(numerical_features, categorical_features):
    """
    Create preprocessing pipeline with proper transformations.
    
    Args:
        numerical_features: List of numerical feature names
        categorical_features: List of categorical feature names
        
    Returns:
        ColumnTransformer: Preprocessing pipeline
    """
    # Numerical preprocessing: standardization
    numerical_transformer = StandardScaler()
    
    # Categorical preprocessing: one-hot encoding
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor


def train_model(df, random_state=42):
    """
    Train a gradient boosting model with proper pipeline.
    
    Args:
        df: Input dataframe
        random_state: Random seed for reproducibility
        
    Returns:
        tuple: (trained pipeline, X_train, X_test, y_train, y_test)
    """
    # Get feature groups
    numerical_features, categorical_features, target = get_feature_groups(df)
    
    # Separate features and target
    X = df[numerical_features + categorical_features]
    y = df[target]
    
    # Stratified train-test split to handle class imbalance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Training set class distribution:\n{y_train.value_counts()}")
    
    # Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(numerical_features, categorical_features)
    
    # Create full pipeline with model
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', HistGradientBoostingClassifier(
            random_state=random_state,
            max_iter=100,
            learning_rate=0.1,
            max_depth=5
        ))
    ])
    
    # Train model (fit only on training data to prevent leakage)
    print("\nTraining model...")
    model_pipeline.fit(X_train, y_train)
    print("Model training complete!")
    
    # Save model
    joblib.dump(model_pipeline, 'model_pipeline.pkl')
    print("Model saved to model_pipeline.pkl")
    
    return model_pipeline, X_train, X_test, y_train, y_test


def get_feature_names_after_preprocessing(pipeline, numerical_features, categorical_features):
    """
    Extract feature names after one-hot encoding.
    
    Args:
        pipeline: Trained pipeline
        numerical_features: List of numerical feature names
        categorical_features: List of categorical feature names
        
    Returns:
        list: All feature names after preprocessing
    """
    # Get categorical feature names after one-hot encoding
    preprocessor = pipeline.named_steps['preprocessor']
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    
    # Combine numerical and categorical feature names
    all_feature_names = numerical_features + list(cat_feature_names)
    
    return all_feature_names


if __name__ == "__main__":
    # Load data
    df = load_heart_data()
    
    # Train model
    model_pipeline, X_train, X_test, y_train, y_test = train_model(df)
    
    # Get feature names
    numerical_features, categorical_features, target = get_feature_groups(df)
    feature_names = get_feature_names_after_preprocessing(
        model_pipeline, numerical_features, categorical_features
    )
    print(f"\nTotal features after preprocessing: {len(feature_names)}")
