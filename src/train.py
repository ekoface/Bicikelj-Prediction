import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from tqdm import tqdm  

import torch
import torch.nn as nn

import torch
import torch.nn as nn

class CNNPredictor(nn.Module):
    def __init__(self, num_stations=84, input_seq_len=48, embedding_dim=16):
        super().__init__()
        self.num_stations = num_stations
        self.embedding_dim = embedding_dim
        self.input_seq_len = input_seq_len

        # Station embedding
        self.station_embedding = nn.Embedding(num_stations, embedding_dim)

        # Total input channels after concatenation: original x (1) + time_feats (8) + station_emb (16)
        self.input_channels = 1 + 8 + embedding_dim  # = 25

        # Use Conv2d since the input is [batch, channels, stations, time]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=self.input_channels, out_channels=64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(in_channels=32, out_channels=16, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, self.input_seq_len))  # Output shape: [B, 16, 1, T]
        )

        self.flatten = nn.Flatten()
        self.flattened_size = self._calculate_flattened_size()

        self.fc = nn.Sequential(
            nn.Linear(self.flattened_size, 1024),
            nn.ReLU(),
            nn.Linear(1024, 4 * self.num_stations)
        )

    def _calculate_flattened_size(self):
        dummy = torch.zeros(1, self.input_channels, self.num_stations, self.input_seq_len)
        out = self.conv_layers(dummy)
        return out.numel()

    def forward(self, x, time_feats):
        # x: [B, 48, 84]
        # time_feats: [B, 48, 8]
        batch_size, seq_len, num_stations = x.shape
        assert seq_len == self.input_seq_len and num_stations == self.num_stations

        # Get station embeddings
        station_ids = torch.arange(self.num_stations, device=x.device)
        station_emb = self.station_embedding(station_ids)  # [84, 16]
        station_emb = station_emb.unsqueeze(0).expand(batch_size, -1, -1)  # [B, 84, 16]
        station_emb = station_emb.unsqueeze(1).expand(-1, seq_len, -1, -1)  # [B, 48, 84, 16]

        # Prepare other features
        x = x.unsqueeze(-1)  # [B, 48, 84, 1]
        time_feats = time_feats.unsqueeze(2).expand(-1, -1, num_stations, -1)  # [B, 48, 84, 8]

        # Concatenate on feature dimension
        x_combined = torch.cat([x, time_feats, station_emb], dim=-1)  # [B, 48, 84, 25]
        x_combined = x_combined.permute(0, 3, 2, 1)  # [B, 25, 84, 48]

        # Apply conv2d
        x = self.conv_layers(x_combined)  # [B, 16, 1, 48]
        x = self.flatten(x)
        x = self.fc(x)  # [B, 4 * 84]
        return x.view(-1, 4, self.num_stations)



class BicikeljDataset(Dataset):
    def __init__(self, data, input_len=48, output_len=4, train=True):
        print("Creating dataset... with shapes:", data.shape)      
        self.X, self.y, self.time = [], [], []
        i = 0
       
        while i + input_len + output_len <= len(data):
            self.X.append(data[i:i+input_len,:84])  # 48 steps
            y_data = (data[i+input_len:i+input_len+output_len, :84])
            y_diff = y_data - data[i+input_len-1, :84]  # Calculate difference from last input step
            self.time.append(data[i:i+input_len, 84 :])
            self.y.append(y_diff)  # next 4 steps (only stations)
            if train: i +=1
            else: i += 52
        # self.y.append(data[i+input_len:i+input_len+output_len, :84])  # next 4 steps (only stations)
        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)  # (samples, 48, 88)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32)  # (samples, 4, 84)
        self.time = torch.tensor(np.array(self.time), dtype=torch.float32)  # (samples, 4, 4)
        print("Dataset created with shapes:", self.X.shape, self.y.shape, self.time.shape)
      
    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.time[idx]


# Add time-based features
def add_time_features(df):
    # Extract time components
    df['hour'] = df['datetime'].dt.hour
    df['day'] = df['datetime'].dt.day
    df['weekday'] = df['datetime'].dt.weekday
    df['month'] = df['datetime'].dt.month

    # Add sine and cosine transformations
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)  # Assuming max days in a month is 31
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
    df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)
    df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)


def train_model(model, dataloader, test_dataloader, device,):
    # Train the model
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    total_val_los = 0
    num_epochs = 5
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_val_los = 0
        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=True)
        for X_batch, y_batch, time in loop:
            X_batch, y_batch, time = X_batch.to(device), y_batch.to(device), time.to(device)
            optimizer.zero_grad()
            preds = model(X_batch,time)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(dataloader):.4f}")
            

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(dataloader):.4f}")
        for val_x, val_y, time_y in test_dataloader:
            val_x, val_y, time_y = val_x.to(device), val_y.to(device), time_y.to(device)
            with torch.no_grad():
                val_preds = model(val_x,time_y)
                val_loss = loss_fn(val_preds, val_y)
                total_val_los+= val_loss.item()
        
        
        print(f"Validation Loss: {total_val_los/len(test_dataloader):.4f}")

# ----- Step 5: Predict on Test Data -----
test_df = pd.read_csv("bicikelj_test.csv")

test_df['datetime'] = pd.to_datetime(test_df.iloc[:, 0])

add_time_features(test_df)





def predict(model, model_name="model"):
    all_predictions = []
    print(f"Predicting with {model_name}...")
    i = 0
    with torch.no_grad():
        while i + 48 + 4 <= len(test_df):
            section = test_df.iloc[i:i+48+4]

            # Extract station data and time features
            station = section.iloc[:, 1:85]
            time_feat = section[['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos']]
            section_input = pd.concat([station, time_feat], axis=1).values

            # Only take the first 48 rows for input
            station_input = section_input[:48, :]  # Only station data (first 84 columns)
            x_input = torch.tensor(station_input, dtype=torch.float32).unsqueeze(0).to(device)
            station_input = station_input[:, :84]  # Keep only the station data (first 84 columns)
            # Predict and adjust predictions
            y_pred = model(x_input)[0].cpu().numpy()  # (4, 84)
           # print(f"Predictions shape: {y_pred.shape}")  # Debugging line
           # print(f"station_input shape: {station_input.shape}")  # Debugging line
            y_pred += station_input[-1]  # Add the last row of station data (shape: (84,))
            y_pred = np.clip(y_pred, 0, None)  # Ensure no negative predictions

            # Prepare the output DataFrame
            to_predict = section.iloc[-4:].copy()
            to_predict.iloc[:, 1:85] = y_pred  # Update station predictions
            all_predictions.append(to_predict)

            i += 52  # Skip by full input+output block
    return all_predictions 

def train_predict(models, model_names, dataloader, test_dataloader, device):
    for model, model_name in zip(models, model_names):
        print(f"Training {model_name}...")
        model.train()
        train_model(model, dataloader, test_dataloader, device)
        print(f"Finished training {model_name}.")
    all_predictions_dict = {}
    for model, model_name in zip(models, model_names):
        print(f"Predicting with {model_name}...")
        model.eval()
        model.to(device)
        all_predictions = predict(model, model_name)
        all_predictions_dict[model_name] = pd.concat(all_predictions, ignore_index=True)
    return all_predictions_dict

df = pd.read_csv("bicikelj_train.csv")
df.ffill(inplace=True)

# Convert datetime column
df['datetime'] = pd.to_datetime(df.iloc[:, 0])

add_time_features(df)


station_data = df.iloc[:, 1:85]  
time_features = df[['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos']]
full_data = pd.concat([station_data, time_features], axis=1).values  # (N, 88)

train_data = full_data[:int(0.90 * len(full_data))]  # First 95% for training
test_data = full_data[int(0.90 * len(full_data)):]  # Last 5% for testing

print("Train size:", train_data.size, "Test size:", test_data.size)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset = BicikeljDataset(train_data[:1000],train=True)
test_dataset = BicikeljDataset(test_data, train=False)
dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)
# ----- Step 3: Define CNN Model -----class CNNPredictor(nn.Module):import torch.nn as nn



    
# ----- Step 4: Train the TensorFlow/Keras Model -----
model = CNNPredictor().to(device)

# Prepare data for TensorFlow
 

# ----- Step 6: Save Predictions -----
#avg predictions# Concatenate predictions from each model

models = [model]
model_names = ["model1"]
#models = [model, model2, midel3, model4, model5, model6, model7, model8, model9, model10]
#model_names = ["model1"]
all_predictions_dict = train_predict(models, model_names, dataloader, test_dataloader, device)
for model_name, predictions in all_predictions_dict.items():
    print(f"Processing predictions for {model_name}...")
    timestamps = predictions['timestamp']  
    predictions = predictions.drop(columns=['hour', 'day', 'weekday', 'month'] , errors='ignore')  # Drop time features
    # drop the sin cos features
    predictions = predictions.drop(columns=['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos'], errors='ignore')
    all_predictions_dict[model_name] = predictions  # Store the processed predictions
# Drop unnecessary columns (e.g., time-based features) but keep the timestamp

#predictions1 = predictions1.drop(columns=['timestamp', 'hour', 'day', 'weekday', 'month', 'datetime'], errors='ignore')

# Ensure all DataFrames have the same shape and alignment
# Ensure all DataFrames have the same shape and alignment
# Ensure all DataFrames have the same shape and alignment
predictions_comb = None
for model_name, predictions in all_predictions_dict.items():
    # Drop non-numeric columns (e.g., timestamp) before performing arithmetic
    numeric_predictions = predictions.select_dtypes(include=[np.number])
    
    if predictions_comb is None:
        predictions_comb = numeric_predictions.copy()
    else:
        predictions_comb += numeric_predictions

# Separate the timestamp column
timestamps = all_predictions_dict[model_names[0]]['timestamp']  # Use the timestamp from the first model

# Compute the element-wise average for numeric columns
predictions_comb /= len(all_predictions_dict)

# Reattach the timestamp column
predictions_comb.insert(0, 'timestamp', timestamps)

# Save the averaged predictions to a CSV file
predictions_comb.to_csv("averaged_predictions.csv", index=False)
print("✅ Saved averaged predictions to averaged_predictions.csv.")