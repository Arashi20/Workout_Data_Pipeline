# After having done the data analysis part in EDA.ipynb, we can now move on 
# to feature engineering in this script.

"""
Advanced feature engineering for workout performance prediction.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def create_rolling_features(df, window_sizes=[7, 14, 30]):
    """
    Create rolling average features for performance metrics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Workout data sorted by date
    window_sizes : list
        Number of days for rolling windows
    """
    df = df.sort_values('date').copy()
    
    # Intensity metric: average weight per rep
    df['intensity'] = df['weight'] / df['reps']
    
    for window in window_sizes:
        # Rolling average volume
        df[f'avg_volume_{window}d'] = df.groupby('exercise')['volume'].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        
        # Rolling max weight
        df[f'max_weight_{window}d'] = df.groupby('exercise')['weight'].transform(
            lambda x: x.rolling(window=window, min_periods=1).max()
        )
        
        # Rolling average reps
        df[f'avg_reps_{window}d'] = df.groupby('exercise')['reps'].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        
        # Rolling average intensity (weight per rep)
        df[f'avg_intensity_{window}d'] = df.groupby('exercise')['intensity'].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
    
    # Relative intensity: current weight as percentage of recent max
    df['relative_intensity'] = (df['weight'] / df['max_weight_30d'] * 100).fillna(100)
    
    return df


def create_progression_features(df):
    """Create features tracking progression over time."""
    df = df.sort_values(['exercise', 'date']).copy()
    
    # Days since last workout for this exercise
    df['days_since_last'] = df.groupby('exercise')['date'].diff().dt.days
    
    # Weight progression (difference from previous session)
    df['weight_change'] = df.groupby('exercise')['weight'].diff()
    
    # Volume progression
    df['volume_change'] = df.groupby('exercise')['volume'].diff()
    
    # Personal record indicator
    df['is_pr'] = df.groupby('exercise')['weight'].transform(
        lambda x: x == x.expanding().max()
    )
    
    # Consecutive sessions without PR (plateau indicator)
    df['sessions_since_pr'] = df.groupby('exercise').apply(
        lambda group: group['is_pr'][::-1].cumsum()[::-1]
    ).reset_index(level=0, drop=True)
    
    # Weight stagnation: no improvement in last N sessions
    df['weight_stagnant_3'] = df.groupby('exercise')['weight'].transform(
        lambda x: (x.rolling(3, min_periods=1).max() == x.shift(3)).astype(int)
    )
    
    # Progression rate: avg weight change per session over last 5 sessions
    df['progression_rate_5'] = df.groupby('exercise')['weight_change'].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    )
    
    # Days since last PR
    def days_since_pr(group):
        pr_dates = group[group['is_pr']]['date']
        return group['date'].apply(lambda x: (x - pr_dates[pr_dates <= x].max()).days if len(pr_dates[pr_dates <= x]) > 0 else np.nan)
    
    df['days_since_pr'] = df.groupby('exercise').apply(days_since_pr).reset_index(level=0, drop=True)
    
    return df


def create_fatigue_indicators(df):
    """Create features indicating potential fatigue."""
    df = df.sort_values('date').copy()
    
    # Workout frequency in last 7 days
    df['workouts_last_7d'] = df.groupby('workout_session_id')['date'].transform(
        lambda x: (x >= x - timedelta(days=7)).sum()
    )
    
    # Total volume in last 7 days
    df['volume_last_7d'] = df.groupby('workout_session_id')['volume'].transform(
        lambda x: x.rolling(window=7, min_periods=1).sum()
    )
    
    # Average sleep quality last 3 sessions
    df['avg_sleep_3sessions'] = df.groupby('workout_session_id')['sleep'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    
    return df


def create_time_features(df):
    """Extract additional temporal features."""
    df = df.copy()
    
    # Week of year
    df['week_of_year'] = df['date'].dt.isocalendar().week
    
    # Day of month
    df['day_of_month'] = df['date'].dt.day
    
    # Is weekend
    df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)
    
    # Time of day category
    df['time_of_day'] = pd.cut(df['hour'], 
                                bins=[0, 12, 18, 24], 
                                labels=['Morning', 'Afternoon', 'Evening'])
    
    return df


def create_all_features(df):
    """Create all engineered features."""
    print("Creating rolling features...")
    df = create_rolling_features(df)
    
    print("Creating progression features...")
    df = create_progression_features(df)
    
    print("Creating fatigue indicators...")
    df = create_fatigue_indicators(df)
    
    print("Creating time features...")
    df = create_time_features(df)
    
    print("Feature engineering complete!")
    return df