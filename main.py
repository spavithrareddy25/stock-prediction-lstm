import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.stock_predictor import StockPredictor

def main():
    print("=======================================================")
    print("   Stock Prediction & Forecasting (Deep Learning)      ")
    print("=======================================================")
    
    while True:
        ticker = input("\nEnter Stock Ticker (e.g., AAPL, TSLA, BTC-USD) or 'q' to quit: ").strip().upper()
        
        if ticker == 'Q':
            break
            
        if not ticker:
            continue
            
        try:
            predictor = StockPredictor(ticker)
            # Training epochs can be adjusted. 
            # 25 is a balance between speed and convergence for a demo.
            predictor.run(epochs=25)
            
            # Ask if user wants to see the plot
            show_plot = input("Show training performance plot? (y/n): ").lower()
            if show_plot == 'y':
                predictor.plot_history()
                
        except Exception as e:
            print(f"Error occurred: {e}")
            
if __name__ == "__main__":
    main()
