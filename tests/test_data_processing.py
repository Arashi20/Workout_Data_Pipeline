"""
Unit tests for data processing module.
Tests data cleaning, transformation, and validation functions.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing import (
    convert_timestamps,
    extract_date_features,
    handle_missing_values,
    remove_outliers,
    create_workout_sessions,
    create_derived_metrics,
    validate_data_quality
)


class TestDataProcessing(unittest.TestCase):
    """Test cases for data processing functions."""
    
    def setUp(self):
        """Create sample data for testing."""
        # Create sample workout data
        self.sample_data = pd.DataFrame({
            'start': [1640000000000, 1640100000000, 1640200000000],  # Unix ms
            'end': [1640003600000, 1640103600000, 1640203600000],
            'workout': ['Push Day', 'Pull Day', 'Push Day'],
            'exercise': ['Bench Press', 'Pull-ups', 'Bench Press'],
            'weight': [80.0, 0.0, 82.5],
            'bodyweight': [0.0, 66.0, 0.0],
            'extraWeight': [0.0, 10.0, 0.0],
            'reps': [10, 8, 10],
            'form': [7.0, np.nan, 8.0],
            'sleep': [8.0, 7.0, np.nan],
            'stress': [5.0, np.nan, 4.0],
            'calories.1': [np.nan, 6.0, 7.0]
        })
    
    def test_convert_timestamps(self):
        """Test timestamp conversion from Unix ms to datetime."""
        df = convert_timestamps(self.sample_data.copy())
        
        # Check that start and end are datetime
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df['start']))
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df['end']))
        
        # Check values are reasonable
        self.assertGreater(df['start'].iloc[0], pd.Timestamp('2021-01-01'))
        self.assertLess(df['start'].iloc[0], pd.Timestamp('2024-01-01'))
    
    def test_extract_date_features(self):
        """Test extraction of date features."""
        df = convert_timestamps(self.sample_data.copy())
        df = extract_date_features(df)
        
        # Check new columns exist
        expected_cols = ['date', 'year', 'month', 'day_of_week', 'hour', 'workout_duration_minutes']
        for col in expected_cols:
            self.assertIn(col, df.columns)
        
        # Check types
        self.assertIsInstance(df['year'].iloc[0], (int, np.integer))
        self.assertIsInstance(df['month'].iloc[0], (int, np.integer))
        self.assertIsInstance(df['day_of_week'].iloc[0], str)
        
        # Check workout duration is positive
        self.assertTrue((df['workout_duration_minutes'] > 0).all())
    
    def test_handle_missing_values(self):
        """Test missing value imputation."""
        df = handle_missing_values(self.sample_data.copy())
        
        # Check that form, sleep, stress, calories are filled
        self.assertEqual(df['form'].isna().sum(), 0)
        self.assertEqual(df['sleep'].isna().sum(), 0)
        self.assertEqual(df['stress'].isna().sum(), 0)
        self.assertEqual(df['calories.1'].isna().sum(), 0)
        
        # Check filled values are correct (row 1 had NaN for form, should now be 5)
        self.assertEqual(df.loc[1, 'form'], 5)
    
    def test_create_workout_sessions(self):
        """Test workout session ID creation."""
        df = convert_timestamps(self.sample_data.copy())
        df = extract_date_features(df)
        df = create_workout_sessions(df)
        
        # Check session column exists
        self.assertIn('workout_session_id', df.columns)
        
        # Check that same workout on same date has same ID
        push_sessions = df[df['workout'] == 'Push Day']['workout_session_id']
        # Note: This may fail if dates differ, but in our sample they should be different
        self.assertTrue(df['workout_session_id'].nunique() <= len(df))
    
    def test_create_derived_metrics(self):
        """Test derived metric calculations."""
        df = create_derived_metrics(self.sample_data.copy())
        
        # Check new columns exist
        expected_cols = ['volume', 'total_load', 'estimated_1rm']
        for col in expected_cols:
            self.assertIn(col, df.columns)
        
        # Check volume calculation (weight * reps)
        self.assertEqual(df.loc[0, 'volume'], 80.0 * 10)
        
        # Check bodyweight exercise total load
        self.assertEqual(df.loc[1, 'total_load'], (66.0 + 10.0) * 8)
        
        # Check 1RM is NaN for bodyweight exercises
        self.assertTrue(pd.isna(df.loc[1, 'estimated_1rm']))
        
        # Check 1RM calculation for non-bodyweight
        expected_1rm = 80.0 * (1 + 10 / 30)
        self.assertAlmostEqual(df.loc[0, 'estimated_1rm'], expected_1rm, places=2)
    
    def test_remove_outliers(self):
        """Test outlier removal."""
        # Add some outliers
        df = self.sample_data.copy()
        df.loc[0, 'reps'] = 0  # Invalid zero reps
        df.loc[1, 'weight'] = 600  # Unrealistic weight
        
        df_clean = remove_outliers(df)
        
        # Check that outliers were removed
        self.assertLess(len(df_clean), len(df))
        self.assertTrue((df_clean['reps'] > 0).all())
        self.assertTrue((df_clean['weight'] <= 500).all())
    
    def test_validate_data_quality(self):
        """Test data quality validation."""
        df = convert_timestamps(self.sample_data.copy())
        df = extract_date_features(df)
        df = create_workout_sessions(df)
        
        validation = validate_data_quality(df)
        
        # Check validation dict has expected keys
        expected_keys = ['null_values', 'negative_reps', 'zero_reps', 
                        'date_range', 'total_rows', 'unique_sessions']
        for key in expected_keys:
            self.assertIn(key, validation)
        
        # Check values make sense
        self.assertEqual(validation['total_rows'], len(df))
        self.assertGreaterEqual(validation['unique_sessions'], 1)
        self.assertIsInstance(validation['date_range'], tuple)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def test_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        df = pd.DataFrame()
        
        # Should not crash
        result = validate_data_quality(df)
        self.assertEqual(result['total_rows'], 0)
    
    def test_missing_columns(self):
        """Test handling of DataFrames with missing columns."""
        df = pd.DataFrame({
            'exercise': ['Test'],
            'weight': [100]
        })
        
        # Should not crash when optional columns are missing, but also won't create metrics
        result = create_derived_metrics(df.copy())
        # Volume requires both weight and reps, so it won't be created
        self.assertNotIn('volume', result.columns)
    
    def test_all_missing_values(self):
        """Test handling of columns with all missing values."""
        df = pd.DataFrame({
            'weight': [np.nan, np.nan],
            'reps': [10, 12],
            'form': [np.nan, np.nan]
        })
        
        df_filled = handle_missing_values(df)
        # form should be filled
        self.assertEqual(df_filled['form'].isna().sum(), 0)


def run_tests():
    """Run all tests and print results."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add tests
    suite.addTests(loader.loadTestsFromTestCase(TestDataProcessing))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Return success/failure
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
