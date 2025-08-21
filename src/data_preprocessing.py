import pandas as pd
import numpy as np

def load_data(train_path, test_path, metadata_path):
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    meta_data = pd.read_csv(metadata_path)
    return train_data, test_data, meta_data

def preprocess_data(train_data):
    # Add timestamp features
    train_data['hour'] = pd.to_datetime(train_data['timestamp']).dt.hour
    train_data['day_of_week'] = pd.to_datetime(train_data['timestamp']).dt.dayofweek
    train_data['month'] = pd.to_datetime(train_data['timestamp']).dt.month
    train_data['is_weekend'] = train_data['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

    # Normalize features
    train_data['hour'] = train_data['hour'] / 23.0
    train_data['day_of_week'] = train_data['day_of_week'] / 6.0
    train_data['month'] = train_data['month'] / 12.0

    # Remove timestamp column, keep only bike counts and features
    station_names = train_data.columns[1:-4]  # Exclude timestamp and new features
    train_values = train_data[station_names].values

    # Define lengths
    INPUT_LEN = 48
    TARGET_LEN = 4

    # Initialize lists for inputs (X) and targets (y)
    X_list = []
    y_list = []

    # Sliding window for training data
    for i in range(len(train_values) - INPUT_LEN - TARGET_LEN + 1):
        seq = train_values[i:i + INPUT_LEN + TARGET_LEN]  # Extract a sequence of length 48 + 4
        X = seq[:INPUT_LEN]  # First 48 time steps
        y = seq[INPUT_LEN:]  # Next 4 time steps
        X_list.append(X)
        y_list.append(y)

    # Convert to NumPy arrays
    X_array = np.stack(X_list)  # Shape: (num_samples, 48, num_features)
    y_array = np.stack(y_list)  # Shape: (num_samples, 4, num_features)

    return X_array, y_array

def main():
    train_data, test_data, meta_data = load_data('data/bicikelj_train.csv', 'data/bicikelj_test.csv', 'data/bicikelj_metadata.csv')
    X_array, y_array = preprocess_data(train_data)
    print("Input shape:", X_array.shape)
    print("Output shape:", y_array.shape)

if __name__ == "__main__":
    main()