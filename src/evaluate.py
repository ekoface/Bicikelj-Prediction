import pandas as pd
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from model import BikePredictorWithAttention  # Adjust the import based on your model's name

def evaluate_model(model, test_loader):
    model.eval()  # Set the model to evaluation mode
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            preds = model(batch_x)
            val_preds.append(preds.numpy())
            val_targets.append(batch_y.numpy())

    # Convert predictions and targets to NumPy arrays
    val_preds = np.concatenate(val_preds, axis=0)
    val_targets = np.concatenate(val_targets, axis=0)

    # Calculate Mean Squared Error and Mean Absolute Error
    mse = mean_squared_error(val_targets.reshape(-1), val_preds.reshape(-1))
    mae = mean_absolute_error(val_targets.reshape(-1), val_preds.reshape(-1))

    print(f"Validation Mean Squared Error: {mse:.4f}")
    print(f"Validation Mean Absolute Error: {mae:.4f}")

if __name__ == "__main__":
    # Load your test data and create DataLoader here
    # Example:
    # test_dataset = BikeDataset(X_test, y_test)
    # test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Load the trained model
    model = BikePredictorWithAttention(input_size=84, hidden_size=128)  # Adjust parameters as needed
    model.load_state_dict(torch.load('path_to_your_trained_model.pth'))  # Load your trained model

    # Evaluate the model
    evaluate_model(model, test_loader)