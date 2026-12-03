
import os
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus


# ---------------------------------
# Load credentials
# ---------------------------------

load_dotenv()

API_KEY = os.getenv("APCA_API_KEY")
API_SECRET = os.getenv("APCA_API_SECRET")

if not API_KEY or not API_SECRET:
    raise ValueError("Alpaca credentials not found in .env")


# ---------------------------------
# Connect to PAPER account
# ---------------------------------

trading_client = TradingClient(
    API_KEY,
    API_SECRET,
    paper=True
)

account = trading_client.get_account()

print("Connected to Alpaca PAPER account.")
print(f"Account status: {account.status}")


# ---------------------------------
# Load LightGBM model
# ---------------------------------

model = lgb.Booster(
    model_file="lightgbm_model.txt"
)

print("LightGBM model loaded.")


# ---------------------------------
# Get market data
# ---------------------------------

data_client = StockHistoricalDataClient(
    API_KEY,
    API_SECRET
)

symbol = "AAPL"

end = datetime.now(timezone.utc)
start = end - timedelta(hours=2)

request = StockBarsRequest(
    symbol_or_symbols=symbol,
    timeframe=TimeFrame(5, TimeFrameUnit.Minute),
    start=start,
    end=end,
    feed="iex"
)

bars = data_client.get_stock_bars(request)
df = bars.df.reset_index()

if df.empty:
    raise ValueError("No market data was returned.")


# ---------------------------------
# Prepare model features
# ---------------------------------

df["price_range"] = df["high"] - df["low"]
df["recent_return"] = df["close"].pct_change()
df = df.dropna()

if df.empty:
    raise ValueError("Not enough data to calculate features.")

latest = df.iloc[-1]

features = pd.DataFrame([{
    "close": latest["close"],
    "volume": latest["volume"],
    "price_range": latest["price_range"],
    "recent_return": latest["recent_return"]
}])


# ---------------------------------
# Make prediction
# ---------------------------------

prediction = model.predict(features)[0]

if prediction > 0.002:
    decision = "BUY"
elif prediction < -0.002:
    decision = "SELL"
else:
    decision = "HOLD"


timestamp = datetime.now(timezone.utc).isoformat()

print()
print("======================================")
print("PAPER TRADING MODEL")
print("======================================")

print(f"Time: {timestamp}")
print(f"Symbol: {symbol}")
print(f"Price: ${latest['close']:.2f}")
print(f"Predicted return: {prediction:.6f}")
print(f"Decision: {decision}")


# ---------------------------------
# Check existing position
# ---------------------------------

positions = trading_client.get_all_positions()

position = next(
    (p for p in positions if p.symbol == symbol),
    None
)

# Check for pending orders
open_orders = trading_client.get_orders(
    filter=GetOrdersRequest(
        status=QueryOrderStatus.OPEN,
        symbols=[symbol]
    )
)

order_status = "NO ORDER"
order_id = ""
order_qty = 0


# ---------------------------------
# Submit PAPER order if eligible
# ---------------------------------

if open_orders:
    order_status = "SKIPPED: Existing order is pending"
    print("\nNo order submitted: an AAPL order is already pending.")

elif decision == "BUY":

    if position is not None:
        order_status = "SKIPPED: Already own AAPL"
        print("\nNo order submitted: AAPL is already in the account.")

    else:
        order = trading_client.submit_order(
            order_data=MarketOrderRequest(
                symbol=symbol,
                qty=1,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY
            )
        )

        order_status = str(order.status)
        order_id = str(order.id)
        order_qty = 1

        print("\nPAPER BUY order submitted.")
        print(f"Order ID: {order_id}")
        print(f"Status: {order_status}")


elif decision == "SELL":

    if position is None:
        order_status = "SKIPPED: No shares owned"
        print("\nNo order submitted: no AAPL shares are owned.")

    else:
        quantity = min(1.0, float(position.qty))

        order = trading_client.submit_order(
            order_data=MarketOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )
        )

        order_status = str(order.status)
        order_id = str(order.id)
        order_qty = quantity

        print("\nPAPER SELL order submitted.")
        print(f"Order ID: {order_id}")
        print(f"Status: {order_status}")


else:
    print("\nHOLD decision: no order submitted.")


# ---------------------------------
# Save decision history
# ---------------------------------

decision_row = pd.DataFrame([{
    "timestamp": timestamp,
    "symbol": symbol,
    "price": latest["close"],
    "prediction": prediction,
    "decision": decision
}])

decision_file = "paper_trading_log.csv"

decision_row.to_csv(
    decision_file,
    mode="a",
    header=not os.path.exists(decision_file),
    index=False
)


# ---------------------------------
# Save order history
# ---------------------------------

order_row = pd.DataFrame([{
    "timestamp": timestamp,
    "symbol": symbol,
    "decision": decision,
    "order_status": order_status,
    "order_id": order_id,
    "quantity": order_qty
}])

order_file = "paper_orders.csv"

order_row.to_csv(
    order_file,
    mode="a",
    header=not os.path.exists(order_file),
    index=False
)

print()
print("======================================")
print("PAPER TRADING SUMMARY")
print("======================================")
print(f"Decision log: {decision_file}")
print(f"Order log: {order_file}")
print("Paper account only. No real-money orders.")
