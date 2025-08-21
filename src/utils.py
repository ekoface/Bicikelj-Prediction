import pandas as pd
import numpy as np

def load_data(file_path):
    """Load CSV data from the specified file path."""
    return pd.read_csv(file_path)

def add_time_features(df):
    """Add time-related features to the DataFrame."""
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour / 23.0  # Normalize hour
    df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek / 6.0  # Normalize day of week
    df['month'] = pd.to_datetime(df['timestamp']).dt.month / 12.0  # Normalize month
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)  # Weekend indicator
    return df

def create_sequences(data, input_len=48, target_len=4):
    """Create input and output sequences from the data."""
    X, y = [], []
    for i in range(len(data) - input_len - target_len + 1):
        seq = data[i:i + input_len + target_len]
        X.append(seq[:input_len])
        y.append(seq[input_len:])
    return np.array(X), np.array(y)

def normalize_data(data):
    """Normalize the data to the range [0, 1]."""
    return (data - np.min(data)) / (np.max(data) - np.min(data))