import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def download_data(ticker, period='2y'):
    """
    Downloads historical stock data for the given ticker.
    
    Args:
        ticker (str): The stock symbol (e.g., 'AAPL', 'GOOGL').
        period (str): The period of data to download (default '2y').
        
    Returns:
        pd.DataFrame: The historical data.
    """
    print(f"Downloading data for {ticker}...")
    # Get data up to today + 1 day to ensure we have the absolute latest closed candle
    end_date = datetime.now() + timedelta(days=1)
    data = yf.download(ticker, period=period, progress=False)
    
    if data.empty:
        raise ValueError(f"No data found for ticker {ticker}. Please check the symbol.")
        
    # Handle MultiIndex columns if present (common in new yfinance versions)
    if isinstance(data.columns, pd.MultiIndex):
        # If we downloaded a single ticker, the columns might be ('Close', 'AAPL')
        # We just want the price type ('Close')
        try:
            data.columns = data.columns.get_level_values(0)
        except IndexError:
            pass

    # Reset index to make Date a column
    data.reset_index(inplace=True)
    return data
