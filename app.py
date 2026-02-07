# app.py
# =========================================================
# Combined API:
# 1) Price Recommend (LSTM + RF) -> /get_price_per_flower
# 2) Cheapest Market Finder (XGBoost pipeline) -> /cheapest, /best_only
# Uses dataset: data/prices.csv
# =========================================================

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import re

app = FastAPI(title="Vinuri Flower API")

# ----------------------------
# PATHS
# ----------------------------
DATA_PATH = Path("data/prices.csv")

# Price recommend artifacts
PRICE_RF_PATH = Path("artifacts/price_prediction/price_recommend_model.pkl")
PRICE_PREP_PATH = Path("artifacts/price_prediction/price_recommend_preprocessor.pkl")
PRICE_LSTM_PATH = Path("artifacts/price_prediction/price_recommend_lstm_model.keras")


# ----------------------------
# CONFIG
# ----------------------------
SEQ_LEN = 8

# ----------------------------
# LOAD DATASET
# ----------------------------
if not DATA_PATH.exists():
    raise RuntimeError(
        "Dataset not found. Put your CSV here: D:\\Vinuri_Backend\\data\\prices.csv "
        "(relative path: data/prices.csv)"
    )

df = pd.read_csv(DATA_PATH)
required_cols = ["date", "shop", "variety", "size", "seller_price_per_stem", "units_sold"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise RuntimeError(f"prices.csv missing columns: {missing}")

df["date"] = pd.to_datetime(df["date"])

# Normalized shop list (for cheapest-market endpoint)
shops = sorted(df["shop"].astype(str).str.strip().str.lower().unique().tolist())
if not shops:
    raise RuntimeError("No shops found in prices.csv")

# ----------------------------
# LOAD PRICE RECOMMEND MODELS
# ----------------------------
try:
    rf_model = joblib.load(PRICE_RF_PATH)
    preprocessor = joblib.load(PRICE_PREP_PATH)
    lstm = tf.keras.models.load_model(PRICE_LSTM_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load price recommend artifacts: {e}")



# ----------------------------
# HELPERS (price recommend)
# ----------------------------
def round_to_half(x: float) -> float:
    return round(float(x) * 2) / 2

def build_sequence_from_prices(prices: np.ndarray) -> np.ndarray:
    prices = prices.astype("float32")
    seq = np.zeros((SEQ_LEN, 5), dtype="float32")
    for i in range(SEQ_LEN):
        p = float(prices[i])
        lag1 = float(prices[i - 1]) if i - 1 >= 0 else p
        lag2 = float(prices[i - 2]) if i - 2 >= 0 else p
        lag4 = float(prices[i - 4]) if i - 4 >= 0 else p
        ema4 = float(pd.Series(prices[: i + 1]).ewm(span=4, adjust=False).mean().iloc[-1])
        seq[i] = [p, lag1, lag2, lag4, ema4]
    return seq

def predict_from_sequence(shop: str, variety: str, size: str, units_sold: float, seq: np.ndarray) -> float:
    if seq.shape != (SEQ_LEN, 5):
        raise ValueError(f"sequence must be shape ({SEQ_LEN},5). Got {seq.shape}")

    lstm_pred = float(lstm.predict(seq[np.newaxis, :, :], verbose=0).ravel()[0])

    lag_1 = float(seq[-1, 0])
    lag_2 = float(seq[-2, 0])
    lag_4 = float(seq[-4, 0])
    ema_4 = float(pd.Series(seq[:, 0]).ewm(span=4, adjust=False).mean().iloc[-1])

    row = pd.DataFrame([{
        "shop": shop,
        "variety": variety,
        "size": size,
        "lstm_pred": lstm_pred,
        "units_sold": float(units_sold),
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_4": lag_4,
        "ema_4": ema_4,
    }])

    X = preprocessor.transform(row)
    return float(rf_model.predict(X)[0])

# ----------------------------
# SAMIS calculation
# ----------------------------
def calculate_samis(prices: np.ndarray, predicted_price: float):
    prices = np.array(prices, dtype=float)
    mean_price = np.mean(prices) if len(prices) > 0 else 1.0
    std_price = np.std(prices) if len(prices) > 0 else 0.0

    # 1. Sustainability Score
    if mean_price - std_price <= predicted_price <= mean_price + std_price:
        sustainability_score = 40
    elif mean_price - 1.5*std_price <= predicted_price <= mean_price + 1.5*std_price:
        sustainability_score = 30
    elif mean_price - 2*std_price <= predicted_price <= mean_price + 2*std_price:
        sustainability_score = 20
    else:
        sustainability_score = 10

    if sustainability_score >= 30:
        sustainability_label = "Sustainable"
    elif 20 <= sustainability_score < 30:
        sustainability_label = "Moderate"
    else:
        sustainability_label = "Not Sustainable"

    # 2. Trend Score
    recent_prices = prices[-7:] if len(prices) >= 7 else prices
    if len(recent_prices) == 0 or recent_prices[0] == 0:
        change_pct = 0.0
    else:
        change_pct = (predicted_price - recent_prices[0]) / recent_prices[0] * 100

    if change_pct > 3:
        trend_score = 30
        trend_label = "Rising"
    elif -3 <= change_pct <= 3:
        trend_score = 15
        trend_label = "Stable"
    else:
        trend_score = 5
        trend_label = "Falling"

    # 3. Risk / Volatility
    cv = std_price / mean_price if mean_price != 0 else 0.0
    if cv < 0.05:
        risk_score = 30
        risk_label = "Low"
    elif 0.05 <= cv <= 0.1:
        risk_score = 20
        risk_label = "Medium"
    else:
        risk_score = 10
        risk_label = "High"

    # Final SAMIS
    samis_score = min(max(sustainability_score + trend_score + risk_score, 0), 100)

    return {
        "samis_score": samis_score,
        "sustainability": sustainability_label,
        "trend": {
            "label": trend_label,
            "change_percent": round(change_pct, 2)
        },
        "risk": {
            "level": risk_label,
            "volatility": round(cv, 4)
        }
    }

# ----------------------------
# Price prediction with padding for missing history
# ----------------------------
def get_price_per_flower_message_only(date_str: str, shop: str, variety: str, size: str):
    target_date = pd.to_datetime(date_str).normalize()

    hist = df[
        (df["shop"] == shop) &
        (df["variety"] == variety) &
        (df["size"] == size) &
        (df["date"] < target_date)
    ].sort_values("date")

    hist_last = hist.tail(SEQ_LEN)
    prices = hist_last["seller_price_per_stem"].to_numpy(dtype="float32")

    # --- PAD sequence if not enough history ---
    if len(prices) < SEQ_LEN:
        if len(prices) == 0:
            fallback_price = float(df["seller_price_per_stem"].mean())
            prices = np.full(SEQ_LEN, fallback_price, dtype="float32")
        else:
            prices = np.pad(prices, (SEQ_LEN - len(prices), 0), 'edge')

    seq = build_sequence_from_prices(prices)

    # Units sold
    if len(hist_last) > 0:
        units_sold = float(hist_last["units_sold"].iloc[-1])
    else:
        units_sold = 10  # default

    predicted_price = predict_from_sequence(shop, variety, size, units_sold, seq)
    price_lkr = round_to_half(predicted_price)

    # SAMIS calculation
    samis = calculate_samis(prices, predicted_price)

    return {
        "price_lkr": price_lkr,
        "samis": samis
    }

# ----------------------------
# HELPERS (cheapest market)
# ----------------------------
def normalize_text(x: str) -> str:
    return str(x).strip().lower()

def normalize_size(x: str) -> str:
    x = str(x).strip().lower()
    x = re.sub(r"\s+", "", x)
    x = x.replace("-", "")
    return x

def extract_length_cm(size_str: str) -> float:
    m = re.search(r"(\d+)", str(size_str))
    return float(m.group(1)) if m else np.nan

def build_cheapest_features(date_str: str, variety: str, size: str, units_sold: float):
    dt = pd.to_datetime(date_str, errors="coerce", dayfirst=True)
    if pd.isna(dt):
        raise HTTPException(status_code=400, detail="Invalid date. Use YYYY-MM-DD or 9/2/2024")

    year, month, day, dow = dt.year, dt.month, dt.day, dt.dayofweek
    v = normalize_text(variety)
    s = normalize_size(size)
    length_cm = extract_length_cm(s)

    rows = []
    for shop in shops:
        rows.append({
            "shop": shop,
            "variety": v,
            "size": s,
            "length_cm": length_cm,
            "year": year,
            "month": month,
            "day": day,
            "dow": dow,
            "units_sold": float(units_sold),
        })
    return pd.DataFrame(rows), str(dt.date())

# ----------------------------
# ENDPOINTS
# ----------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "data_rows": int(len(df)),
        "min_date": str(df["date"].min().date()),
        "max_date": str(df["date"].max().date()),
        "shops_count": len(shops),
        "cheapest_model_loaded": bool(cheapest_pipe is not None),
        "cheapest_model_error": cheapest_pipe_load_error
    }

@app.get("/shops")
def list_shops():
    return {"shops": shops}

# --- Price recommend ---
@app.post("/get_price_per_flower")
def get_price_per_flower(payload: dict):
    try:
        date_str = payload["date"]
        shop = payload["shop"]
        variety = payload["variety"]
        size = payload["size"]
    except Exception:
        raise HTTPException(status_code=400, detail="Payload must include: date, shop, variety, size")

    result = get_price_per_flower_message_only(date_str, shop, variety, size)

    msg = (
        f"💐 Price per flower on {date_str} for {shop}, {variety} ({size}) is Rs. {result['price_lkr']:.2f}\n"
        f"SAMIS Score: {result['samis']['samis_score']} ({result['samis']['sustainability']})\n"
        f"Trend: {result['samis']['trend']['label']} ({result['samis']['trend']['change_percent']}%)\n"
        f"Risk Level: {result['samis']['risk']['level']} (volatility {result['samis']['risk']['volatility']})"
    )

    return {"message": msg, "data": result}

# --- Cheapest market ---
@app.post("/cheapest")
def cheapest(payload: dict):
    if cheapest_pipe is None:
        raise HTTPException(
            status_code=500,
            detail=f"Cheapest model not loaded: {cheapest_pipe_load_error}"
        )

    try:
        date_str = payload["date"]
        variety = payload["variety"]
        size = payload["size"]
        units_sold = float(payload.get("units_sold", 10))
        top_n = int(payload.get("top_n", 10))
    except Exception:
        raise HTTPException(status_code=400, detail="Need: date, variety, size. Optional: units_sold, top_n")

    if top_n < 1:
        raise HTTPException(status_code=400, detail="top_n must be >= 1")

    X_inf, dt_out = build_cheapest_features(date_str, variety, size, units_sold)

    try:
        preds = cheapest_pipe.predict(X_inf)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cheapest prediction failed: {e}")

    out = pd.DataFrame({
        "shop": X_inf["shop"],
        "predicted_price": preds.astype(float)
    }).sort_values("predicted_price").head(top_n).reset_index(drop=True)

    best = out.iloc[0]
    msg = (
        f"✅ Cheapest predicted price on {dt_out} for {normalize_text(variety)} ({normalize_size(size)}) "
        f"is Rs. {best['predicted_price']:.2f} at '{best['shop']}'"
    )

    return {"message": msg}

@app.post("/best_only")
def best_only(payload: dict):
    payload = {**payload, "top_n": 1}
    res = cheapest(payload)
    return {"message": res["message"]}
