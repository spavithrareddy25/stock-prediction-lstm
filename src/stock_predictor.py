import numpy as np
import pandas as pd
from .data_loader import download_data
from .preprocessing import DataPreprocessor
from .model import LSTMModel
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class StockPredictor:
    def __init__(self, ticker, seq_length=60):
        self.ticker = ticker
        self.seq_length = seq_length
        self.preprocessor = DataPreprocessor()
        self.model = None
        self.data = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def run(self, epochs=25, batch_size=32, hidden_dim=50):
        print(f"Starting process for {self.ticker} on {self.device}...")
        
        # 1. Load Data
        df = download_data(self.ticker)
        self.data = df
        
        # Use 'Close' price
        data_values = df['Close'].values
        
        # 2. Preprocess
        scaled_data = self.preprocessor.fit_transform(data_values)
        
        # Create sequences
        X, y = self.preprocessor.create_sequences(scaled_data, self.seq_length)
        
        # Convert to Tensors
        X_tensor = torch.from_numpy(X).float().unsqueeze(-1) # [samples, seq_len, 1]
        y_tensor = torch.from_numpy(y).float().view(-1, 1)   # [samples, 1]
        
        # Move to device
        X_tensor = X_tensor.to(self.device)
        y_tensor = y_tensor.to(self.device)
        
        # 3. Build Model
        print("Building model...")
        self.model = LSTMModel(input_dim=1, hidden_dim=hidden_dim, output_dim=1, num_layers=2)
        self.model.to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        
        # 4. Train
        print("Training model...")
        self.model.train()
        
        # Simple training loop
        dataset_size = X_tensor.size(0)
        
        for epoch in range(epochs):
            permutation = torch.randperm(dataset_size)
            
            epoch_loss = 0
            
            for i in range(0, dataset_size, batch_size):
                indices = permutation[i:i+batch_size]
                batch_x, batch_y = X_tensor[indices], y_tensor[indices]
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
            if (epoch+1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/dataset_size:.6f}")
        
        # 5. Predict Next Day
        self.model.eval()
        with torch.no_grad():
            # Get the last sequence from the data
            last_sequence = scaled_data[-self.seq_length:]
            last_sequence_tensor = torch.from_numpy(last_sequence).float().view(1, self.seq_length, 1).to(self.device)
            
            predicted_scaled = self.model(last_sequence_tensor)
            predicted_price = self.preprocessor.inverse_transform(predicted_scaled.cpu().numpy())[0][0]
        
        last_date = df['Date'].iloc[-1]
        
        # Handle weekends/holidays roughly (just show 'Next Trading Day')
        print(f"\n--------------------------------------------------")
        print(f"Prediction for {self.ticker}")
        print(f"Last available data date: {last_date.date()}")
        print(f"Last closing price: {df['Close'].iloc[-1]:.2f}")
        print(f"PREDICTED price for next trading day: {predicted_price:.2f}")
        print(f"--------------------------------------------------\n")
        
        return predicted_price
        
    def plot_history(self):
        """
        Optional: Predict on training set to show fit.
        """
        if self.model is None or self.data is None:
            print("Model not trained yet.")
            return

        self.model.eval()
        data_values = self.data['Close'].values
        scaled_data = self.preprocessor.transform(data_values)
        X, _ = self.preprocessor.create_sequences(scaled_data, self.seq_length)
        
        X_tensor = torch.from_numpy(X).float().unsqueeze(-1).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
            predictions = self.preprocessor.inverse_transform(predictions.cpu().numpy())
        
        # Adjust indices for plotting
        train_plot = np.empty_like(data_values)
        train_plot[:] = np.nan
        # The predictions start at seq_length
        train_plot[self.seq_length:] = predictions.flatten()
        
        plt.figure(figsize=(12, 6))
        plt.plot(self.data['Date'], data_values, label='Actual Price')
        plt.plot(self.data['Date'], train_plot, label='Predicted Price (Training)')
        plt.title(f"{self.ticker} Price Prediction Model")
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.show()
