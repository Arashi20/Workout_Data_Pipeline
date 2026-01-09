import pandas as pd
from datetime import datetime

# Load the dataset (from Data folder)
data = pd.read_csv('Data/Workout_Data.csv')

# Convert all start and end times from Unix timestamp to human-readable format
data['start'] = pd.to_datetime(data['start'], unit='s')
data['end'] = pd.to_datetime(data['end'], unit='s')
