"""
Configuration file for the Workout Data Analysis pipeline.
Contains all paths, parameters, and settings for the data pipeline.
"""

import os
from pathlib import Path

# ===========================
# PROJECT PATHS
# ===========================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'Data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
NOTEBOOKS_DIR = PROJECT_ROOT / 'Notebooks'

# Create directories if they don't exist
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ===========================
# FILE PATHS
# ===========================
RAW_DATA_FILE = RAW_DATA_DIR / 'Workout_Data.csv'
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / 'cleaned_workout_data_sets.csv'
FEATURED_DATA_FILE = PROCESSED_DATA_DIR / 'workout_data_with_features.csv'
DATA_DICTIONARY_FILE = PROCESSED_DATA_DIR / 'Data_Dictionary.md'

# ===========================
# DATA CLEANING SETTINGS
# ===========================
# Columns to keep after cleaning
ESSENTIAL_COLUMNS = [
    'workout', 'start', 'end', 'exercise', 'weight', 'bodyweight',
    'extraWeight', 'reps', 'form', 'sleep', 'calories.1', 'stress'
]

# Default values for missing data
DEFAULT_FILL_VALUES = {
    'form': 5,           # Neutral form quality
    'sleep': 5,          # Neutral sleep quality
    'stress': 5,         # Neutral stress level
    'calories.1': 5,     # Neutral calorie intake
    'bodyweight': 66,    # Default bodyweight (kg) if missing
    'extraWeight': 0     # No extra weight by default
}

# Workouts to exclude (outliers)
EXCLUDE_WORKOUTS = ['Neck + jaw workout', 'Neck workout']

# ===========================
# FEATURE ENGINEERING SETTINGS
# ===========================
# Rolling window sizes (in days)
ROLLING_WINDOWS = [7, 14, 30]

# Feature categories
FEATURE_CATEGORIES = {
    'rolling': ['avg_volume_{}d', 'max_weight_{}d', 'avg_reps_{}d', 'avg_intensity_{}d'],
    'progression': ['days_since_last', 'weight_change', 'volume_change', 'is_pr', 
                   'sessions_since_pr', 'weight_stagnant_3', 'progression_rate_5', 'days_since_pr'],
    'fatigue': ['workouts_last_7d', 'volume_last_7d', 'avg_sleep_3sessions'],
    'temporal': ['week_of_year', 'day_of_month', 'is_weekend', 'time_of_day']
}

# ===========================
# PREDICTIVE MODELING SETTINGS
# ===========================
# Train-test split ratio
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Model parameters
MODEL_PARAMS = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'random_state': RANDOM_STATE
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': RANDOM_STATE
    },
    'ridge': {
        'alpha': 1.0,
        'random_state': RANDOM_STATE
    }
}

# Minimum data requirements for modeling
MIN_SESSIONS_FOR_MODELING = 15
MIN_SETS_FOR_EXERCISE = 10

# Time-based filtering (for recent data analysis)
RECENT_DATA_WINDOW_DAYS = 180  # Last 6 months

# ===========================
# VISUALIZATION SETTINGS
# ===========================
FIGURE_DPI = 300
FIGURE_SIZE = (12, 6)
PLOT_STYLE = 'seaborn-v0_8-darkgrid'

# ===========================
# LOGGING SETTINGS
# ===========================
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = PROJECT_ROOT / 'pipeline.log'

# ===========================
# VALIDATION SETTINGS
# ===========================
# Data quality checks
MAX_WEIGHT_KG = 500  # Maximum realistic weight
MIN_REPS = 1         # Minimum reps per set
MAX_REPS = 50        # Maximum realistic reps per set
MIN_REST_SECONDS = 0
MAX_REST_SECONDS = 600  # 10 minutes max rest

# ===========================
# EXPORTS & OUTPUTS
# ===========================
SAVE_VISUALIZATIONS = True
VISUALIZATION_DIR = FEATURES_DATA_DIR
EXPORT_FORMAT = 'csv'  # Options: 'csv', 'parquet', 'pickle'
