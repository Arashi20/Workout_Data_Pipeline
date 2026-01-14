"""
Data processing module for workout data cleaning and transformation.
Extracted from Data_Cleaning.ipynb for production use.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from config.config import (
    ESSENTIAL_COLUMNS, DEFAULT_FILL_VALUES, EXCLUDE_WORKOUTS,
    MAX_WEIGHT_KG, MIN_REPS, MAX_REPS
)

# Setup logging
logger = logging.getLogger(__name__)


def load_raw_data(file_path):
    """
    Load raw workout data from CSV file.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to the raw CSV file
        
    Returns:
    --------
    pd.DataFrame
        Raw workout data
    """
    logger.info(f"Loading raw data from {file_path}")
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Successfully loaded {len(df)} rows")
        return df
    except Exception as e:
        logger.error(f"Failed to load data: {str(e)}")
        raise


def convert_timestamps(df):
    """
    Convert Unix timestamps (milliseconds) to datetime objects.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'start' and 'end' columns in Unix ms
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with converted datetime columns
    """
    logger.info("Converting timestamps to datetime")
    df = df.copy()
    df['start'] = pd.to_datetime(df['start'], unit='ms')
    df['end'] = pd.to_datetime(df['end'], unit='ms')
    return df


def extract_date_features(df):
    """
    Extract date and time features from start timestamp.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'start' datetime column
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional date features
    """
    logger.info("Extracting date features")
    df = df.copy()
    df['date'] = df['start'].dt.date
    df['year'] = df['start'].dt.year
    df['month'] = df['start'].dt.month
    df['day_of_week'] = df['start'].dt.day_name()
    df['hour'] = df['start'].dt.hour
    df['workout_duration_minutes'] = (df['end'] - df['start']).dt.total_seconds() / 60
    return df


def handle_missing_values(df):
    """
    Fill missing values according to configuration.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with potential missing values
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with filled missing values
    """
    logger.info("Handling missing values")
    df = df.copy()
    
    # Fill neutral values for form, sleep, stress, calories
    for col, value in DEFAULT_FILL_VALUES.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)
    
    # Special handling for bodyweight: if 0, replace with default
    if 'bodyweight' in df.columns:
        df.loc[df['bodyweight'] == 0, 'bodyweight'] = DEFAULT_FILL_VALUES['bodyweight']
        df['bodyweight'] = df['bodyweight'].fillna(0)
    
    # Fill extraWeight with 0
    if 'extraWeight' in df.columns:
        df['extraWeight'] = df['extraWeight'].fillna(0)
    
    return df


def remove_outliers(df):
    """
    Remove outlier workouts and invalid data points.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned workout data
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with outliers removed
    """
    logger.info("Removing outliers and invalid data")
    df = df.copy()
    
    initial_count = len(df)
    
    # Remove excluded workout types
    df = df[~df['workout'].isin(EXCLUDE_WORKOUTS)]
    
    # Remove rows with zero reps (data entry errors)
    df = df[df['reps'] > 0]
    
    # Remove unrealistic values
    if 'weight' in df.columns:
        df = df[df['weight'] <= MAX_WEIGHT_KG]
    
    if 'reps' in df.columns:
        df = df[(df['reps'] >= MIN_REPS) & (df['reps'] <= MAX_REPS)]
    
    removed_count = initial_count - len(df)
    logger.info(f"Removed {removed_count} outlier/invalid rows")
    
    return df


def create_workout_sessions(df):
    """
    Create unique workout session identifiers by grouping sets.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned workout data
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with workout_session_id column
    """
    logger.info("Creating workout session identifiers")
    df = df.copy()
    df['workout_session_id'] = df.groupby(['workout', 'date']).ngroup()
    logger.info(f"Created {df['workout_session_id'].nunique()} unique workout sessions")
    return df


def create_derived_metrics(df):
    """
    Create derived metrics like volume, total load, and estimated 1RM.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned workout data
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with derived metrics
    """
    logger.info("Creating derived metrics")
    df = df.copy()
    
    # Volume: weight * reps (only if both columns exist)
    if 'weight' in df.columns and 'reps' in df.columns:
        df['volume'] = df['weight'] * df['reps']
    else:
        logger.warning("Missing 'weight' or 'reps' column, skipping volume calculation")
    
    # Total load including bodyweight exercises
    if all(col in df.columns for col in ['weight', 'reps', 'bodyweight', 'extraWeight']):
        df['total_load'] = df.apply(
            lambda row: (row['bodyweight'] + row['extraWeight']) * row['reps'] 
            if row['bodyweight'] > 0 else row['weight'] * row['reps'], 
            axis=1
        )
    else:
        logger.warning("Missing columns for total_load calculation, skipping")
    
    # Estimated 1RM using Epley formula (for non-bodyweight exercises only)
    if all(col in df.columns for col in ['weight', 'reps', 'bodyweight']):
        df['estimated_1rm'] = df.apply(
            lambda row: row['weight'] * (1 + row['reps'] / 30) 
            if row['weight'] > 0 and row['reps'] > 0 and row['bodyweight'] == 0 
            else np.nan, 
            axis=1
        )
    else:
        logger.warning("Missing columns for 1RM calculation, skipping")
    
    logger.info("Derived metrics created: volume, total_load, estimated_1rm")
    return df


def validate_data_quality(df):
    """
    Perform data quality validation checks.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned workout data
        
    Returns:
    --------
    dict
        Dictionary with validation results
    """
    logger.info("Validating data quality")
    
    validation_results = {
        'null_values': df.isnull().sum().to_dict(),
        'negative_reps': (df['reps'] < 0).sum() if 'reps' in df.columns else 0,
        'negative_weight': (df['weight'] < 0).sum() if 'weight' in df.columns else 0,
        'zero_reps': (df['reps'] == 0).sum() if 'reps' in df.columns else 0,
        'date_range': (df['date'].min(), df['date'].max()) if 'date' in df.columns else (None, None),
        'future_dates': (df['date'] > datetime.now().date()).sum() if 'date' in df.columns else 0,
        'total_rows': len(df),
        'unique_sessions': df['workout_session_id'].nunique() if 'workout_session_id' in df.columns else 0,
        'unique_exercises': df['exercise'].nunique() if 'exercise' in df.columns else 0
    }
    
    logger.info(f"Validation complete: {validation_results['total_rows']} rows, "
                f"{validation_results['unique_sessions']} sessions, "
                f"{validation_results['unique_exercises']} exercises")
    
    return validation_results


def clean_workout_data(input_file, output_file=None):
    """
    Complete data cleaning pipeline.
    
    Parameters:
    -----------
    input_file : str or Path
        Path to raw data CSV
    output_file : str or Path, optional
        Path to save cleaned data (if None, doesn't save)
        
    Returns:
    --------
    pd.DataFrame
        Cleaned workout data
    dict
        Validation results
    """
    logger.info("="*50)
    logger.info("STARTING DATA CLEANING PIPELINE")
    logger.info("="*50)
    
    # Load data
    df = load_raw_data(input_file)
    
    # Convert timestamps
    df = convert_timestamps(df)
    
    # Drop unnecessary columns (keep only essential ones)
    if ESSENTIAL_COLUMNS:
        available_cols = [col for col in ESSENTIAL_COLUMNS if col in df.columns]
        df = df[available_cols]
        logger.info(f"Kept {len(available_cols)} essential columns")
    
    # Extract date features
    df = extract_date_features(df)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Remove outliers
    df = remove_outliers(df)
    
    # Create workout sessions
    df = create_workout_sessions(df)
    
    # Create derived metrics
    df = create_derived_metrics(df)
    
    # Validate data quality
    validation_results = validate_data_quality(df)
    
    # Save if output file specified
    if output_file:
        df.to_csv(output_file, index=False)
        logger.info(f"Cleaned data saved to: {output_file}")
    
    logger.info("="*50)
    logger.info("DATA CLEANING COMPLETE")
    logger.info("="*50)
    
    return df, validation_results
