"""
Main pipeline script for Workout Data Analysis.
Orchestrates the entire data pipeline from raw data to predictive modeling.

Usage:
    python strength_analysis.py --mode [clean|features|analyze|all]
    
Options:
    --mode: Pipeline stage to run
        - clean: Run data cleaning only
        - features: Run feature engineering only (requires cleaned data)
        - analyze: Print analysis summary only
        - all: Run complete pipeline (default)
    --input: Path to raw data file (optional, uses config default)
    --output: Path to save output (optional, uses config default)
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Import modules
from config.config import (
    RAW_DATA_FILE, CLEANED_DATA_FILE, FEATURED_DATA_FILE,
    DATA_DICTIONARY_FILE, PROCESSED_DATA_DIR
)
from src.data_processing import clean_workout_data, validate_data_quality
from src.feature_engineering import create_all_features
from src.utils import (
    setup_logging, print_section_header, print_dataframe_summary,
    create_data_dictionary, calculate_summary_statistics,
    export_summary_report, benchmark_function
)


@benchmark_function
def run_data_cleaning(input_file=None, output_file=None):
    """
    Run the data cleaning pipeline.
    
    Parameters:
    -----------
    input_file : str or Path, optional
        Path to raw data (default from config)
    output_file : str or Path, optional
        Path to save cleaned data (default from config)
        
    Returns:
    --------
    pd.DataFrame
        Cleaned workout data
    """
    if input_file is None:
        input_file = RAW_DATA_FILE
    if output_file is None:
        output_file = CLEANED_DATA_FILE
    
    print_section_header("STAGE 1: DATA CLEANING")
    
    # Run cleaning pipeline
    df_cleaned, validation = clean_workout_data(input_file, output_file)
    
    # Print summary
    print_dataframe_summary(df_cleaned, "Cleaned Data")
    
    print("\nValidation Results:")
    print(f"  • Total rows: {validation['total_rows']}")
    print(f"  • Unique sessions: {validation['unique_sessions']}")
    print(f"  • Unique exercises: {validation['unique_exercises']}")
    print(f"  • Date range: {validation['date_range'][0]} to {validation['date_range'][1]}")
    print(f"  • Data quality issues: {validation['zero_reps']} zero reps, "
          f"{validation['future_dates']} future dates")
    
    return df_cleaned


@benchmark_function
def run_feature_engineering(input_file=None, output_file=None):
    """
    Run feature engineering pipeline.
    
    Parameters:
    -----------
    input_file : str or Path, optional
        Path to cleaned data (default from config)
    output_file : str or Path, optional
        Path to save featured data (default from config)
        
    Returns:
    --------
    pd.DataFrame
        Data with engineered features
    """
    if input_file is None:
        input_file = CLEANED_DATA_FILE
    if output_file is None:
        output_file = FEATURED_DATA_FILE
    
    print_section_header("STAGE 2: FEATURE ENGINEERING")
    
    # Load cleaned data
    print(f"Loading cleaned data from {input_file}")
    df = pd.read_csv(input_file)
    df['date'] = pd.to_datetime(df['date'])
    
    # Convert day_of_week to proper type if exists
    if 'day_of_week' in df.columns:
        df['day_of_week'] = pd.Categorical(df['day_of_week'])
    
    # Create features
    df_featured = create_all_features(df)
    
    # Save featured data
    df_featured.to_csv(output_file, index=False)
    print(f"\n✓ Featured data saved to {output_file}")
    
    # Print summary
    print_dataframe_summary(df_featured, "Featured Data")
    
    # Show new features
    original_cols = set(df.columns)
    new_cols = set(df_featured.columns) - original_cols
    print(f"\nNew features created: {len(new_cols)}")
    if len(new_cols) <= 20:
        for col in sorted(new_cols):
            print(f"  • {col}")
    else:
        print(f"  {', '.join(sorted(list(new_cols)[:20]))}...")
    
    return df_featured


def run_analysis(input_file=None):
    """
    Run analysis and generate reports.
    
    Parameters:
    -----------
    input_file : str or Path, optional
        Path to featured data (default from config)
    """
    if input_file is None:
        input_file = FEATURED_DATA_FILE
    
    print_section_header("STAGE 3: ANALYSIS & REPORTING")
    
    # Load featured data
    print(f"Loading featured data from {input_file}")
    df = pd.read_csv(input_file)
    
    # Calculate statistics
    stats = calculate_summary_statistics(df)
    
    # Print statistics
    print("\n📊 Workout Statistics:")
    print(f"  • Total sets: {stats['total_sets']:,}")
    print(f"  • Total sessions: {stats['total_sessions']:,}")
    print(f"  • Unique exercises: {stats['unique_exercises']}")
    print(f"  • Unique workouts: {stats['unique_workouts']}")
    print(f"  • Date range: {stats['date_range']['start']} to {stats['date_range']['end']}")
    print(f"  • Average sets per session: {stats['avg_sets_per_session']:.1f}")
    
    if 'total_volume' in stats:
        print(f"  • Total volume: {stats['total_volume']:,.0f} kg")
        print(f"  • Average volume per set: {stats['avg_volume_per_set']:.1f} kg")
    
    if 'avg_weight' in stats:
        print(f"  • Average weight: {stats['avg_weight']:.1f} kg")
        print(f"  • Max weight: {stats['max_weight']:.1f} kg")
    
    if 'avg_reps' in stats:
        print(f"  • Average reps: {stats['avg_reps']:.1f}")
    
    # Export reports
    summary_file = PROCESSED_DATA_DIR / 'summary_statistics.json'
    export_summary_report(stats, summary_file)
    print(f"\n✓ Summary statistics exported to {summary_file}")
    
    # Create data dictionary
    create_data_dictionary(df, DATA_DICTIONARY_FILE)
    print(f"✓ Data dictionary created at {DATA_DICTIONARY_FILE}")
    
    # Top exercises
    print("\n🏋️ Top 10 Exercises by Frequency:")
    top_exercises = df['exercise'].value_counts().head(10)
    for i, (exercise, count) in enumerate(top_exercises.items(), 1):
        print(f"  {i:2d}. {exercise:<40s} - {count:4d} sets")
    
    print("\n✓ Analysis complete!")
    print(f"\n📂 All outputs saved to: {PROCESSED_DATA_DIR}")


def run_full_pipeline(raw_data_path=None):
    """
    Run the complete end-to-end pipeline.
    
    Parameters:
    -----------
    raw_data_path : str or Path, optional
        Path to raw data file (default from config)
    """
    if raw_data_path is None:
        raw_data_path = RAW_DATA_FILE
    
    print_section_header("WORKOUT DATA ANALYSIS PIPELINE", char='=', width=80)
    print(f"Starting full pipeline execution...")
    print(f"Raw data: {raw_data_path}")
    print(f"Output directory: {PROCESSED_DATA_DIR}\n")
    
    # Stage 1: Data Cleaning
    df_cleaned = run_data_cleaning(raw_data_path, CLEANED_DATA_FILE)
    
    # Stage 2: Feature Engineering
    df_featured = run_feature_engineering(CLEANED_DATA_FILE, FEATURED_DATA_FILE)
    
    # Stage 3: Analysis & Reporting
    run_analysis(FEATURED_DATA_FILE)
    
    print_section_header("PIPELINE COMPLETE", char='=', width=80)
    print("✅ All stages completed successfully!")
    print(f"\nNext steps:")
    print(f"  1. Review data quality in {CLEANED_DATA_FILE}")
    print(f"  2. Explore features in {FEATURED_DATA_FILE}")
    print(f"  3. Run Notebooks/EDA.ipynb for exploratory analysis")
    print(f"  4. Run Notebooks/Predictive_Modeling.ipynb for ML models")
    print(f"\n{'='*80}\n")


def main():
    """Main entry point for the pipeline."""
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description="Workout Data Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--mode',
        choices=['clean', 'features', 'analyze', 'all'],
        default='all',
        help='Pipeline stage to run (default: all)'
    )
    parser.add_argument(
        '--input',
        type=str,
        help='Path to input data file (optional)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Path to output file (optional)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    
    try:
        # Run requested stage
        if args.mode == 'clean':
            run_data_cleaning(args.input, args.output)
        elif args.mode == 'features':
            run_feature_engineering(args.input, args.output)
        elif args.mode == 'analyze':
            run_analysis(args.input)
        else:  # 'all'
            run_full_pipeline(args.input)
            
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()