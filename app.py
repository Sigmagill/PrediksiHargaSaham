from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

def load_data(ticker):
    return pd.read_csv(f"data_{ticker}.csv")

def load_models(ticker):
    return joblib.load(f"models_{ticker}.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/history")
def history():
    ticker = request.args.get("ticker", "BBCA")
    n = int(request.args.get("n", 200))

    df = load_data(ticker)
    sub = df.tail(n)

    return jsonify({
        "dates": sub["Date"].astype(str).tolist(),
        "close": sub["Close"].tolist()
    })

@app.route("/api/predict")
def predict():
    ticker = request.args.get("ticker", "BBCA")
    days = int(request.args.get("days", 30))
    model_name = request.args.get("model", "linear")

    df = load_data(ticker)
    models = load_models(ticker)

    if model_name not in models:
        return jsonify({"error": "Model tidak ditemukan"}), 400

    model_info = models[model_name]
    model = model_info['model']

    t_last = int(df["t"].max())
    t_future = np.arange(t_last + 1, t_last + days + 1).reshape(-1, 1)
    preds = model.predict(t_future).tolist()

    last_date = pd.to_datetime(df["Date"].iloc[-1])
    future_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, days + 1)]

    return jsonify({
        "ticker": ticker,
        "model": model_name,
        "mae": model_info["mae"],
        "mse": model_info["mse"],
        "rmse": model_info["rmse"],
        "future_dates": future_dates,
        "predictions": preds
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)
