import yfinance as yf
import pandas as pd

def get_stock_data(ticker, period="1y", interval="1d"):
    
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        if df.empty:
            return None
        return df
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def get_ticker_info(ticker):
    
    try:
        stock = yf.Ticker(ticker)
        return stock.info
    except Exception as e:
        print(f"Error fetching info for {ticker}: {e}")
        return {}

def calculate_technical_indicators(df):
    
    df = df.copy()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    return df
