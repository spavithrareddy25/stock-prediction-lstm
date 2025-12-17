import numpy as np
from sklearn.preprocessing import MinMaxScaler

class DataPreprocessor:
    def __init__(self, feature_range=(0, 1)):
        self.scaler = MinMaxScaler(feature_range=feature_range)
        
    def fit_transform(self, data):
        """
        Fits the scaler and transforms the data.
        Assumes data is a 1D numpy array or pandas Series of prices.
        """
        # Reshape to (n_samples, 1)
        data = np.array(data).reshape(-1, 1)
        return self.scaler.fit_transform(data)
    
    def transform(self, data):
        """
        Transforms new data using the fitted scaler.
        """
        data = np.array(data).reshape(-1, 1)
        return self.scaler.transform(data)
        
    def inverse_transform(self, data):
        """
        Inverse transforms the data to original scale.
        """
        return self.scaler.inverse_transform(data)

    def create_sequences(self, data, seq_length=60):
        """
        Creates sequences for LSTM training.
        
        Args:
            data (np.array): Scaled data.
            seq_length (int): Length of input sequence.
            
        Returns:
            tuple: (X, y)
        """
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:(i + seq_length), 0])
            y.append(data[i + seq_length, 0])
            
        return np.array(X), np.array(y)
