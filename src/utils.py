"""
Utility functions for the workout data analysis pipeline.
Contains helper functions for logging, file I/O, visualization, and data validation.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
import json
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config.config import LOG_LEVEL, LOG_FORMAT, LOG_FILE


def setup_logging(log_file=None, log_level=None):
    """
    Configure logging for the pipeline.
    
    Parameters:
    -----------
    log_file : str or Path, optional
        Path to log file (default from config)
    log_level : str, optional
        Logging level (default from config)
    """
    if log_file is None:
        log_file = LOG_FILE
    if log_level is None:
        log_level = LOG_LEVEL
    
    # Create formatter
    formatter = logging.Formatter(LOG_FORMAT)
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    
    # Root logger configuration
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level))
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def print_section_header(title, char='=', width=70):
    """
    Print a formatted section header.
    
    Parameters:
    -----------
    title : str
        Section title
    char : str
        Character to use for border
    width : int
        Total width of header
    """
    border = char * width
    print(f"\n{border}")
    print(f"{title:^{width}}")
    print(f"{border}\n")


def print_dataframe_summary(df, name="DataFrame"):
    """
    Print a comprehensive summary of a DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to summarize
    name : str
        Name of the dataset
    """
    print_section_header(f"{name} Summary")
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nData types:")
    print(df.dtypes.value_counts())
    print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    if 'date' in df.columns:
        print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")
    
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values!")


def save_dataframe(df, file_path, format='csv'):
    """
    Save DataFrame to file with appropriate format.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to save
    file_path : str or Path
        Output file path
    format : str
        Format to save ('csv', 'parquet', 'pickle')
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'csv':
        df.to_csv(file_path, index=False)
    elif format == 'parquet':
        df.to_parquet(file_path, index=False)
    elif format == 'pickle':
        df.to_pickle(file_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    logging.info(f"Saved {len(df)} rows to {file_path}")


def load_dataframe(file_path, format=None):
    """
    Load DataFrame from file with automatic format detection.
    
    Parameters:
    -----------
    file_path : str or Path
        Input file path
    format : str, optional
        Format to load (auto-detected if None)
        
    Returns:
    --------
    pd.DataFrame
        Loaded DataFrame
    """
    file_path = Path(file_path)
    
    if format is None:
        format = file_path.suffix[1:]  # Remove dot from extension
    
    if format == 'csv':
        df = pd.read_csv(file_path)
    elif format == 'parquet':
        df = pd.read_parquet(file_path)
    elif format == 'pickle' or format == 'pkl':
        df = pd.read_pickle(file_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    logging.info(f"Loaded {len(df)} rows from {file_path}")
    return df


def create_data_dictionary(df, output_file):
    """
    Generate a data dictionary (markdown) describing all columns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to document
    output_file : str or Path
        Path to save markdown file
    """
    output_file = Path(output_file)
    
    with open(output_file, 'w') as f:
        f.write("# Data Dictionary\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Total Rows:** {len(df)}\n\n")
        f.write(f"**Total Columns:** {len(df.columns)}\n\n")
        f.write("---\n\n")
        
        for col in df.columns:
            f.write(f"## {col}\n\n")
            f.write(f"- **Type:** {df[col].dtype}\n")
            f.write(f"- **Non-Null Count:** {df[col].notna().sum()}\n")
            f.write(f"- **Missing Values:** {df[col].isna().sum()} ({df[col].isna().sum()/len(df)*100:.1f}%)\n")
            
            if pd.api.types.is_numeric_dtype(df[col]):
                f.write(f"- **Min:** {df[col].min()}\n")
                f.write(f"- **Max:** {df[col].max()}\n")
                f.write(f"- **Mean:** {df[col].mean():.2f}\n")
                f.write(f"- **Median:** {df[col].median():.2f}\n")
            elif pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == 'object':
                f.write(f"- **Unique Values:** {df[col].nunique()}\n")
                if df[col].nunique() <= 10:
                    f.write(f"- **Values:** {', '.join(map(str, df[col].unique()))}\n")
            
            f.write("\n")
    
    logging.info(f"Data dictionary saved to {output_file}")


def calculate_summary_statistics(df):
    """
    Calculate comprehensive summary statistics for workout data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Workout data
        
    Returns:
    --------
    dict
        Summary statistics
    """
    stats = {
        'total_sets': len(df),
        'total_sessions': df['workout_session_id'].nunique() if 'workout_session_id' in df.columns else None,
        'unique_exercises': df['exercise'].nunique() if 'exercise' in df.columns else None,
        'unique_workouts': df['workout'].nunique() if 'workout' in df.columns else None,
        'date_range': {
            'start': str(df['date'].min()) if 'date' in df.columns else None,
            'end': str(df['date'].max()) if 'date' in df.columns else None
        },
        'avg_sets_per_session': len(df) / df['workout_session_id'].nunique() if 'workout_session_id' in df.columns else None
    }
    
    if 'volume' in df.columns:
        stats['total_volume'] = df['volume'].sum()
        stats['avg_volume_per_set'] = df['volume'].mean()
    
    if 'weight' in df.columns:
        stats['avg_weight'] = df['weight'].mean()
        stats['max_weight'] = df['weight'].max()
    
    if 'reps' in df.columns:
        stats['avg_reps'] = df['reps'].mean()
    
    return stats


def export_summary_report(stats, output_file):
    """
    Export summary statistics to JSON file.
    
    Parameters:
    -----------
    stats : dict
        Summary statistics dictionary
    output_file : str or Path
        Path to save JSON file
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=4, default=str)
    
    logging.info(f"Summary report saved to {output_file}")


def filter_recent_data(df, days=180, date_column='date'):
    """
    Filter DataFrame to only recent data within specified days.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Workout data
    days : int
        Number of days to keep
    date_column : str
        Name of the date column
        
    Returns:
    --------
    pd.DataFrame
        Filtered DataFrame
    """
    if date_column not in df.columns:
        logging.warning(f"Column '{date_column}' not found. Returning original DataFrame.")
        return df
    
    cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=days)
    df_filtered = df[pd.to_datetime(df[date_column]) >= cutoff_date].copy()
    
    logging.info(f"Filtered to last {days} days: {len(df_filtered)} rows (from {len(df)} total)")
    return df_filtered


def get_top_exercises(df, n=5, column='exercise', sort_by='count'):
    """
    Get top N exercises by frequency or total volume.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Workout data
    n : int
        Number of top exercises to return
    column : str
        Column name for exercise
    sort_by : str
        'count' or 'volume'
        
    Returns:
    --------
    pd.Series
        Top exercises with counts/volumes
    """
    if sort_by == 'count':
        top = df[column].value_counts().head(n)
    elif sort_by == 'volume' and 'volume' in df.columns:
        top = df.groupby(column)['volume'].sum().sort_values(ascending=False).head(n)
    else:
        raise ValueError(f"Invalid sort_by: {sort_by}")
    
    logging.info(f"Top {n} exercises by {sort_by}:")
    for i, (ex, val) in enumerate(top.items(), 1):
        logging.info(f"  {i}. {ex}: {val}")
    
    return top


def validate_file_exists(file_path, raise_error=True):
    """
    Check if a file exists.
    
    Parameters:
    -----------
    file_path : str or Path
        File path to check
    raise_error : bool
        Whether to raise error if file doesn't exist
        
    Returns:
    --------
    bool
        True if file exists, False otherwise
    """
    file_path = Path(file_path)
    exists = file_path.exists()
    
    if not exists and raise_error:
        raise FileNotFoundError(f"File not found: {file_path}")
    
    return exists


def benchmark_function(func):
    """
    Decorator to benchmark function execution time.
    
    Parameters:
    -----------
    func : function
        Function to benchmark
    """
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        result = func(*args, **kwargs)
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        logging.info(f"Function '{func.__name__}' completed in {duration:.2f} seconds")
        return result
    return wrapper
