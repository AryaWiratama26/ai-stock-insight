import streamlit as st
import pandas as pd
from stock.stock_data import get_stock_data, get_ticker_info, calculate_technical_indicators
from utils.charts import create_stock_chart
from models.prediction import predict_stock_price
from sentiment.sentiment_analysis import fetch_stock_news, get_sentiment_summary

# Page Config
st.set_page_config(page_title="AI Stock Market Insight Tool", layout="wide")

# Sidebar Configuration
st.sidebar.title("Configuration")
ticker = st.sidebar.text_input("Enter Ticker Symbol", value="AAPL").upper()
period = st.sidebar.selectbox("Analysis Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
model_choice = st.sidebar.selectbox("Prediction Model", ["Linear Regression", "Random Forest", "SVR", "LSTM (Deep Learning)"])

# Title
st.title("AI Stock Market Insight Tool")
st.markdown("Automated Platform for Stock Research, Forecasting, and Sentiment Analysis.")

if ticker:
    # Fetch Data
    with st.spinner('Accessing market data...'):
        df = get_stock_data(ticker, period=period)
        info = get_ticker_info(ticker)
    
    if df is not None:
        # Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        current_price = df['Close'].iloc[-1]
        price_change = current_price - df['Close'].iloc[-2]
        pct_change = (price_change / df['Close'].iloc[-2]) * 100
        
        col1.metric("Price", f"${current_price:.2f}", f"{price_change:.2f} ({pct_change:.2f}%)")
        col2.metric("Market Cap", info.get('marketCap', 'N/A'))
        col3.metric("Div. Yield", f"{info.get('dividendYield', 0)*100:.2f}%" if info.get('dividendYield') else "N/A")
        col4.metric("52W Range", f"${info.get('fiftyTwoWeekLow', 0):.2f} - ${info.get('fiftyTwoWeekHigh', 0):.2f}")

        # Core Visualization
        df = calculate_technical_indicators(df)
        fig = create_stock_chart(df, ticker)
        st.plotly_chart(fig, width='stretch')

        # Advanced Analysis Section
        st.divider()
        pred_col, sent_col = st.columns(2)

        with pred_col:
            st.header(f"AI Prediction: {model_choice}")
            prediction_days = st.slider("Forecast Days", 1, 30, 7)
            
            # Predict
            with st.spinner(f'Training and generating {model_choice} forecast...'):
                pred_df = predict_stock_price(df, days_to_predict=prediction_days, model_type=model_choice)
            
            if not pred_df.empty:
                st.write(f"Price projections via {model_choice}:")
                st.dataframe(pred_df.set_index('Date'), width='stretch')
                
                # Recommendation Logic
                last_price = df['Close'].iloc[-1]
                future_price = pred_df['Predicted_Close'].iloc[-1]
                change = ((future_price - last_price) / last_price) * 100
                
                if change > 2:
                    rec, color = "Strong Buy / Bullish", "green"
                elif change > 0.5:
                    rec, color = "Buy / Accumulate", "green"
                elif change < -2:
                    rec, color = "Strong Sell / Bearish", "red"
                elif change < -0.5:
                    rec, color = "Sell / Reduce", "orange"
                else:
                    rec, color = "Hold / Neutral", "gray"
                
                st.markdown(f"**ML Recommendation:** <span style='color:{color}; font-weight:bold;'>{rec}</span>", unsafe_allow_html=True)
                st.caption(f"Note: Deep Learning models (LSTM) require more data and epochs for high accuracy. This is a prototype execution.")
            else:
                st.warning("Insufficient historical data for LSTM prediction. Please try a longer Analysis Period.")

        with sent_col:
            st.header("News Sentiment Analysis")
            news = fetch_stock_news(ticker)
            pos, neg, neu = get_sentiment_summary(news)
            
            st.write("Recent news headlines and sentiment scoring:")
            
            for item in news[:4]:
                sentiment_label = "Positive" if item['sentiment'] > 0.05 else "Negative" if item['sentiment'] < -0.05 else "Neutral"
                st.write(f"- {item['title']} (**{sentiment_label}**)")
            
            # Summary stats
            chart_data = pd.DataFrame({
                'Category': ['Positive', 'Negative', 'Neutral'],
                'Score': [pos, neg, neu]
            })
            st.bar_chart(chart_data.set_index('Category'))
            
            avg_pol = sum([n['sentiment'] for n in news]) / len(news) if news else 0
            overall = "Optimistic" if avg_pol > 0.05 else "Pessimistic" if avg_pol < -0.05 else "Neutral"
            st.markdown(f"**Aggregate Market Sentiment:** **{overall}**")

    else:
        st.error(f"Ticker symbol '{ticker}' not found. Please check and try again.")
else:
    st.info("Input a stock ticker symbol (e.g. AAPL, TSLA, MSFT) in the sidebar to begin analysis.")
