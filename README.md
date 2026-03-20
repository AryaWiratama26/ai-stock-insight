# AI Stock Insight

A web-based stock analysis tool that combines financial data visualization, machine learning forecasting, and news sentiment analysis into a single interactive dashboard.

Built as a hands-on exploration of how AI and ML techniques can be applied to real-world financial data.

## What It Does

The dashboard lets you input any stock ticker and instantly get:

- **Price charts** with candlestick view, volume bars, and moving average overlays (MA20, MA50)
- **Price forecasting** using multiple ML models that project prices for up to 30 days ahead
- **News sentiment scoring** that pulls recent headlines and classifies them as positive, negative, or neutral
- **Trade signal** (Buy / Hold / Sell) generated from the forecast output

## Models Available

The prediction engine supports four different approaches, selectable from the sidebar:

| Model | Type | Description |
|---|---|---|
| Linear Regression | Classical ML | Baseline trend extrapolation |
| Random Forest | Ensemble ML | Handles non-linear price patterns |
| SVR | Classical ML | Robust against outliers in price data |
| LSTM | Deep Learning | Recurrent neural network for sequential data (PyTorch) |

Each model trains on historical closing prices and outputs a forecast table with projected prices per day.

## Tech Stack

- Python, Streamlit
- Pandas, NumPy
- Scikit-learn, PyTorch
- Plotly
- TextBlob, BeautifulSoup4
- yfinance

## Project Structure

```
ai-stock-insight/
├── app.py                          # Streamlit dashboard
├── stock/
│   └── stock_data.py               # Data fetching and technical indicators
├── models/
│   └── prediction.py               # ML and Deep Learning models
├── sentiment/
│   └── sentiment_analysis.py       # NLP sentiment pipeline
├── utils/
│   └── charts.py                   # Plotly chart builders
├── requirements.txt
└── .gitignore
```

## Getting Started

```bash
# Clone and enter the project
git clone https://github.com/AryaWiratama26/ai-stock-insight.git
cd ai-stock-insight

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run
streamlit run app.py
```

The app will open at `http://localhost:8501`. Enter a ticker symbol like `AAPL`, `TSLA`, or `BBCA.JK` in the sidebar to start.

## Notes

- LSTM training runs on CPU and is kept lightweight (30 epochs) for fast demo execution. Accuracy improves with more data and longer training.
- Sentiment analysis uses a fallback headline set when live scraping is unavailable.
- This project is for educational and portfolio purposes. It does not provide financial advice.


Made by Arya Wiratama
