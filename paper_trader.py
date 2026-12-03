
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
# SETTINGS
# ---------------------------------

STOCKS = ["AAPL", "MSFT", "NVDA"]

BUY_THRESHOLD = 0.0001
SELL_THRESHOLD = -0.0001

ORDER_QUANTITY = 1


# ---------------------------------
# LOAD CREDENTIALS
# ---------------------------------

load_dotenv()

API_KEY = os.getenv("APCA_API_KEY")
API_SECRET = os.getenv("APCA_API_SECRET")

if not API_KEY or not API_SECRET:
    raise ValueError("Alpaca credentials were not found.")


# ---------------------------------
# CONNECT TO PAPER ACCOUNT
# ---------------------------------

trading_client = TradingClient(
    API_KEY,
    API_SECRET,
    paper=True
)

data_client = StockHistoricalDataClient(
    API_KEY,
    API_SECRET
)

account = trading_client.get_account()

print("Connected to Alpaca PAPER account.")
print("Account status:", account.status)


# ---------------------------------
# LOAD LIGHTGBM MODEL
# ---------------------------------

model = lgb.Booster(
    model_file="lightgbm_model.txt"
)

print("LightGBM model loaded.")


# ---------------------------------
# LOGGING FUNCTION
# ---------------------------------

def save_log(filename, row):

    new_row = pd.DataFrame([row])

    if os.path.exists(filename):
        new_row.to_csv(
            filename,
            mode="a",
            header=False,
            index=False
        )
    else:
        new_row.to_csv(
            filename,
            index=False
        )


# ---------------------------------
# PROCESS EACH STOCK
# ---------------------------------

for symbol in STOCKS:

    print("\n======================================")
    print("PAPER TRADING:", symbol)
    print("======================================")

    timestamp = datetime.now(timezone.utc).isoformat()

    try:

        # Get recent 5-minute market data
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=2)

        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame(
                5,
                TimeFrameUnit.Minute
            ),
            start=start,
            end=end,
            feed="iex"
        )

        bars = data_client.get_stock_bars(request)
        df = bars.df.reset_index()

        if "symbol" in df.columns:
            df = df[df["symbol"] == symbol]

        if len(df) < 2:
            print("Not enough market data. Skipping.")
            continue

        # Prepare model features
        df["price_range"] = df["high"] - df["low"]
        df["recent_return"] = df["close"].pct_change()
        df = df.dropna()

        if df.empty:
            print("No usable data. Skipping.")
            continue

        latest = df.iloc[-1]

        features = pd.DataFrame([{
            "close": latest["close"],
            "volume": latest["volume"],
            "price_range": latest["price_range"],
            "recent_return": latest["recent_return"]
        }])

        # Make prediction
        prediction = float(model.predict(features)[0])

        # Make decision
        if prediction > BUY_THRESHOLD:
            decision = "BUY"

        elif prediction < SELL_THRESHOLD:
            decision = "SELL"

        else:
            decision = "HOLD"

        print("Price: ${:.2f}".format(latest["close"]))
        print("Predicted return: {:.6f}".format(prediction))
        print("Decision:", decision)

        # Save prediction
        save_log("paper_trading_log.csv", {
            "timestamp": timestamp,
            "symbol": symbol,
            "price": latest["close"],
            "prediction": prediction,
            "decision": decision
        })

        # Check existing positions
        positions = trading_client.get_all_positions()

        position = next(
            (p for p in positions if p.symbol == symbol),
            None
        )

        # Check pending orders
        order_request = GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            symbols=[symbol]
        )

        open_orders = trading_client.get_orders(
            filter=order_request
        )

        order_status = "NO ORDER"
        order_id = ""
        quantity = 0

        # ---------------------------------
        # BUY
        # ---------------------------------

        if decision == "BUY":

            if open_orders:
                order_status = "SKIPPED_OPEN_ORDER"
                print("Skipped: an order is already pending.")

            elif position is not None:
                order_status = "SKIPPED_POSITION_EXISTS"
                print("Skipped: position already exists.")

            else:
                order = trading_client.submit_order(
                    order_data=MarketOrderRequest(
                        symbol=symbol,
                        qty=ORDER_QUANTITY,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.DAY
                    )
                )

                order_status = str(order.status)
                order_id = str(order.id)
                quantity = ORDER_QUANTITY

                print("PAPER BUY order submitted.")
                print("Order ID:", order_id)
                print("Status:", order_status)

        # ---------------------------------
        # SELL
        # ---------------------------------

        elif decision == "SELL":

            if open_orders:
                order_status = "SKIPPED_OPEN_ORDER"
                print("Skipped: an order is already pending.")

            elif position is None:
                order_status = "SKIPPED_NO_POSITION"
                print("Skipped: no shares available to sell.")

            else:
                sell_quantity = min(
                    ORDER_QUANTITY,
                    float(position.qty)
                )

                order = trading_client.submit_order(
                    order_data=MarketOrderRequest(
                        symbol=symbol,
                        qty=sell_quantity,
                        side=OrderSide.SELL,
                        time_in_force=TimeInForce.DAY
                    )
                )

                order_status = str(order.status)
                order_id = str(order.id)
                quantity = sell_quantity

                print("PAPER SELL order submitted.")
                print("Order ID:", order_id)
                print("Status:", order_status)

        else:
            print("HOLD decision: no order submitted.")

        # Save order result
        save_log("paper_orders.csv", {
            "timestamp": timestamp,
            "symbol": symbol,
            "decision": decision,
            "order_status": order_status,
            "order_id": order_id,
            "quantity": quantity
        })

    except Exception as error:
        print("Error processing", symbol, ":", error)


# ---------------------------------
# FINISHED
# ---------------------------------

print("\n======================================")
print("PAPER TRADING COMPLETE")
print("======================================")
print("Stocks evaluated:", ", ".join(STOCKS))
print("Decision log: paper_trading_log.csv")
print("Order log: paper_orders.csv")
print("Paper account only. No real-money orders.")
