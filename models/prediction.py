import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from datetime import timedelta

try:

    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False



if TORCH_AVAILABLE:
    class LSTMModel(nn.Module):
        def __init__(self, input_size=1, hidden_layer_size=32, output_size=1):
            super().__init__()
            self.hidden_layer_size = hidden_layer_size
            self.lstm = nn.LSTM(input_size, hidden_layer_size, batch_first=True)
            self.linear = nn.Linear(hidden_layer_size, output_size)

        def forward(self, input_seq):
            lstm_out, _ = self.lstm(input_seq)
            predictions = self.linear(lstm_out[:, -1, :])
            return predictions

def predict_stock_price(df, days_to_predict=7, model_type="Linear Regression"):
    
    if model_type == "LSTM (Deep Learning)" and not TORCH_AVAILABLE:
        

        model_type = "Random Forest"
        
    df = df.reset_index()
    
    # Standard Date Ordinal for Classical Models
    df['Date_Ordinal'] = pd.to_datetime(df['Date']).apply(lambda x: x.toordinal())
    
    if model_type == "LSTM (Deep Learning)":
        return _predict_lstm(df, days_to_predict)

    # Classical Models
    X = df[['Date_Ordinal']].values
    y = df['Close'].values
    
    if model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_type == "SVR":
        model = SVR(kernel='rbf', C=1e3, gamma=0.1)
    else:
        model = LinearRegression()
    
    model.fit(X, y)
    
    # Generate future dates
    last_date = df['Date'].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, days_to_predict + 1)]
    future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
    
    predictions = model.predict(future_ordinals)
    return pd.DataFrame({'Date': future_dates, 'Predicted_Close': predictions})

def _predict_lstm(df, days_to_predict):
    """
    Internal function for LSTM forecasting.
    Includes normalization, windowing, and training loop.
    """
    data = df['Close'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaled_data = scaler.fit_transform(data)
    
    
    lookback = 10
    if len(scaled_data) <= lookback:
     
        return pd.DataFrame()
        
    X_train, y_train = [], []
    for i in range(lookback, len(scaled_data)):
        X_train.append(scaled_data[i-lookback:i, 0])
        y_train.append(scaled_data[i, 0])
    
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_train = torch.FloatTensor(X_train).unsqueeze(-1)
    y_train = torch.FloatTensor(y_train)

    # Initialize model, loss, and optimizer
    model = LSTMModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Training Loop (Fast for demo)
    model.train()
    for epoch in range(30):
        optimizer.zero_grad()
        y_pred = model(X_train)
        loss = criterion(y_pred.squeeze(), y_train)
        loss.backward()
        optimizer.step()

    # Predict Future
    model.eval()
    future_predictions = []
    current_batch = scaled_data[-lookback:].reshape(1, lookback, 1)
    current_batch = torch.FloatTensor(current_batch)

    for _ in range(days_to_predict):
        with torch.no_grad():
            pred = model(current_batch)
            future_predictions.append(pred.item())
            # Update batch: remove first, add prediction
            new_pred = pred.unsqueeze(1)
            current_batch = torch.cat((current_batch[:, 1:, :], new_pred), dim=1)

    # Invert scaling
    future_predictions = np.array(future_predictions).reshape(-1, 1)
    rescaled_preds = scaler.inverse_transform(future_predictions).flatten()

    last_date = df['Date'].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, days_to_predict + 1)]
    
    return pd.DataFrame({'Date': future_dates, 'Predicted_Close': rescaled_preds})
