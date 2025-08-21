import torch
import torch.nn as nn

class BikePredictor(nn.Module):
    def __init__(self, input_size=88, hidden_size=128, output_size=84, num_layers=2):
        super(BikePredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: [B, 48, input_size]
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)  # Initial hidden state
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)  # Initial cell state
        
        out, _ = self.lstm(x, (h0, c0))  # out: [B, 48, hidden_size]
        out = out[:, -4:, :]  # Get the outputs of the last 4 time steps: [B, 4, hidden_size]
        out = self.fc(out)  # Apply the fully connected layer: [B, 4, output_size]
        
        return out
class BikePredictorWithAttention(nn.Module):
    def __init__(self, input_size=88, hidden_size=128, output_size=84, num_layers=2):
        super(BikePredictorWithAttention, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)  # Output size is 84 (bike station values)

    def forward(self, x):
        # x: [B, 48, input_size]
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)  # Initial hidden state
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)  # Initial cell state
        
        out, _ = self.lstm(x, (h0, c0))  # out: [B, 48, hidden_size]
        out = out[:, -4:, :]  # Get the outputs of the last 4 time steps: [B, 4, hidden_size]
        out = self.fc(out)  # Apply the fully connected layer: [B, 4, output_size]
        
        return out

from torch.nn import MultiheadAttention

class BikePredictorWithMultiHeadAttention(nn.Module):
    def __init__(self, input_size=88, hidden_size=128, output_size=84, num_heads=4, num_layers=2):
        super(BikePredictorWithMultiHeadAttention, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # LSTM for sequence modeling
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        
        # Multi-head attention
        self.multihead_attention = MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)
        
        # Fully connected layer for output
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: [B, 48, input_size]
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.hidden_size).to(x.device)  # Initial hidden state
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.hidden_size).to(x.device)  # Initial cell state
        
        # LSTM output
        out, _ = self.lstm(x, (h0, c0))  # out: [B, 48, hidden_size]
        
        # Multi-head attention
        attn_output, _ = self.multihead_attention(out, out, out)  # [B, 48, hidden_size]
        
        # Output for the last 4 time steps
        out = attn_output[:, -4:, :]  # [B, 4, hidden_size]
        out = self.fc(out)  # [B, 4, output_size]
        
        return out