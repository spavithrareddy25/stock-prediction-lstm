from src.stock_predictor import StockPredictor
import sys

# Suppress plotting for test run
import matplotlib.pyplot as plt
plt.show = lambda: None

try:
    # Use a liquid stock like AAPL
    predictor = StockPredictor('AAPL')
    # Run with fewer epochs for speed testing
    price = predictor.run(epochs=1) 
    print(f"Test run successful. Predicted: {price}")
except Exception as e:
    print(f"Test run failed: {e}")
    sys.exit(1)
