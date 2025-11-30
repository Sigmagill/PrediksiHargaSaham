import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

SAHAMS = ["BBCA", "BBRI", "TLKM", "BMRI", "ASII", "UNVR", "CDIA", "BUMI", "COIN"]

def download_data(ticker):
    kode = ticker + ".JK"
    df = yf.download(kode, period="5y")
    df = df.reset_index()
    df = df[['Date', 'Close']]
    df = df.sort_values('Date')
    df['t'] = np.arange(len(df)) + 1
    return df

def train_all_models(df):
    X = df[['t']].values
    y = df['Close'].values

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    def evaluate(model):
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        return mae, mse, rmse

    # Model 1: Linear Regression
    linear = LinearRegression()
    linear.fit(X_train, y_train)
    mae_l, mse_l, rmse_l = evaluate(linear)

    # Model 2: Polynomial Regression
    poly_model = Pipeline([
        ('poly', PolynomialFeatures(degree=3)),
        ('lin', LinearRegression())
    ])
    poly_model.fit(X_train, y_train)
    mae_p, mse_p, rmse_p = evaluate(poly_model)

    # Model 3: SVR
    svr_model = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1))
    ])
    svr_model.fit(X_train, y_train)
    mae_s, mse_s, rmse_s = evaluate(svr_model)

    # Model 4: Random Forest
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    mae_r, mse_r, rmse_r = evaluate(rf)

    return {
        'linear': {'model': linear, 'rmse': rmse_l, 'mse': mse_l, 'mae': mae_l},
        'poly3': {'model': poly_model, 'rmse': rmse_p, 'mse': mse_p, 'mae': mae_p},
        'svr': {'model': svr_model, 'rmse': rmse_s, 'mse': mse_s, 'mae': mae_s},
        'random_forest': {'model': rf, 'rmse': rmse_r, 'mse': mse_r, 'mae': mae_r},
    }


if __name__ == "__main__":
    for t in SAHAMS:
        print(f"=== TRAINING {t} ===")
        df = download_data(t)
        df.to_csv(f"data_{t}.csv", index=False)
        models = train_all_models(df)
        joblib.dump(models, f"models_{t}.pkl")
        print(f"Model {t} selesai!\n")
