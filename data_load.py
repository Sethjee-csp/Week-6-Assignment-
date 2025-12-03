"""
Data loading and exploration for heart disease prediction model.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_heart_data(filepath='heart.csv'):
    """
    Load heart disease dataset.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    # Try multiple possible paths
    possible_paths = [
        filepath,
        'heart.csv',
        'Week 6/heart.csv',
        'data/raw/heart.csv',
        '../heart.csv'
    ]
    
    for path in possible_paths:
        try:
            df = pd.read_csv(path)
            print(f"✓ Successfully loaded data from: {path}")
            return df
        except FileNotFoundError:
            continue
    
    # If none work, raise error with helpful message
    raise FileNotFoundError(
        f"Could not find heart.csv. Tried paths: {possible_paths}\n"
        f"Please ensure heart.csv is in the same directory as the script."
    )


def explore_data(df):
    """
    Perform initial data exploration.
    
    Args:
        df: Input dataframe
    """
    print("Dataset Shape:", df.shape)
    print("\nColumn Data Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nTarget Distribution:")
    print(df['HeartDisease'].value_counts())
    print("\nBasic Statistics:")
    print(df.describe())
    
    return df


def get_feature_groups(df):
    """
    Categorize features into numerical and categorical groups.
    
    Args:
        df: Input dataframe
        
    Returns:
        tuple: (numerical_features, categorical_features)
    """
    # Target variable
    target = 'HeartDisease'
    
    # Numerical features
    numerical_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    
    # Categorical features
    categorical_features = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 
                           'ExerciseAngina', 'ST_Slope']
    
    return numerical_features, categorical_features, target


if __name__ == "__main__":
    # Load and explore data
    df = load_heart_data()
    explore_data(df)
    
    numerical_features, categorical_features, target = get_feature_groups(df)
    print(f"\nNumerical Features ({len(numerical_features)}): {numerical_features}")
    print(f"Categorical Features ({len(categorical_features)}): {categorical_features}")
    print(f"Target: {target}")