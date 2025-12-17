# Stock Prediction & Forecasting using Deep Learning

This project implements a real-time stock prediction system using Long Short-Term Memory (LSTM) neural networks with PyTorch.

## Features
- **Real-Time Data**: Fetches the latest stock market data using Yahoo Finance.
- **Deep Learning**: Uses a multi-layer LSTM model for sequence prediction.
- **Automatic Updates**: The model trains on the most recent data available every time you run it, ensuring predictions adapt to new market trends immediately.
- **Universal**: Works for any ticker symbol (e.g., AAPL, GOOGL, BTC-USD).

## Project Structure
- `main.py`: The entry point application.
- `src/data_loader.py`: Handles data fetching.
- `src/preprocessing.py`: Normalizes data and creates time-series sequences.
- `src/model.py`: PyTorch LSTM model architecture.
- `src/stock_predictor.py`: Core logic for training and prediction.

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script:
```bash
python main.py
```

Enter a stock ticker when prompted (e.g., `NVDA`).
The system will:
1. Download the last 2 years of daily data.
2. Train a fresh LSTM model on this specific stock's history.
3. Predict the closing price for the **next trading day**.

## How it works "Automatically"
Unlike static models, this system does not rely on a stale pre-trained file. By training on-the-fly (or retraining), it guarantees that today's market movements are included in the learning process before making a prediction for tomorrow.
