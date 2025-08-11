#live_trading.py
import time
import pandas as pd
from data_fetcher import fetch_live_data  # Fetch live data
from trade_execution import execute_trade, close_position, set_take_profit, set_stop_loss, set_leverage
from model import PPOAgent  # Use PPO agent for trading decisions
from indicators import preprocess_and_generate_signals, get_funding_rate # Import the signal generation function
from binance.exceptions import BinanceAPIException
from utils import retry_with_backoff, log_message, get_ppo_state
from config import client  # Import client for futures operations


def start_live_trading(symbol, leverage, amount_in_usdt, model):
    """Function to start live trading"""
    try:
        log_message(f"Starting live trading for {symbol} with leverage {leverage} and amount {amount_in_usdt}")

        # Set leverage before starting trading
        set_leverage(symbol=symbol, leverage=leverage)

        # Initialize trading variables
        position = None
        entry_price = None
        stop_loss = None
        take_profit = None
        total_profit = 0
        balance = amount_in_usdt

        while True:
            try:
                # Fetch and preprocess the latest live data
                live_data = fetch_live_data(symbol)
                
                # Log the fetched data to ensure it's not None
                log_message(f"Fetched live data: {live_data}")

                # Check if live_data is None or not a valid DataFrame
                if live_data is None or not isinstance(live_data, pd.DataFrame) or live_data.empty:
                    log_message(f"Error: Live data for {symbol} is None, invalid, or empty during live trading.", level="ERROR")
                    continue  # Skip this loop if live data is not available

                # Ensure 'Close' column exists in the data
                if 'Close' not in live_data.columns:
                    log_message(f"Error: 'Close' column missing in live data for {symbol}.", level="ERROR")
                    continue  # Skip this loop if 'Close' column is missing

                # Preprocess the live data
                live_data = preprocess_and_generate_signals(live_data)
                state = get_ppo_state(live_data)  # Most recent state for PPO model

                # Ensure state is not None or empty
                if state is None or len(state) == 0:
                    log_message("Error: State is None or empty. Skipping this step.", level="ERROR")
                    continue  # Skip the current loop if state is invalid

                # Fetch the current price of the asset
                current_price = live_data['Close'].values[-1]

                # Log current market indicators and price for debugging
                log_message(f"Current State Indicators: RSI={live_data['RSI'].values[-1]}, EMA_21={live_data['EMA_21'].values[-1]}, Price={current_price}")

                # PPO model decides an action (buy, sell, hold)
                action = model.choose_action(state)

                # If no position is open, decide to buy or sell
                if position is None:
                    if action == 1:  # BUY
                        position = "BUY"
                        entry_price = current_price
                        log_message(f"Executing BUY at {entry_price}")
                        execute_trade("BUY", amount_in_usdt, leverage, symbol)
                        stop_loss = set_stop_loss(entry_price, side="BUY", stop_loss_percent=0.02)
                        take_profit = set_take_profit(entry_price, side="BUY", take_profit_percent=0.05)

                    elif action == 2:  # SELL
                        position = "SELL"
                        entry_price = current_price
                        log_message(f"Executing SELL at {entry_price}")
                        execute_trade("SELL", amount_in_usdt, leverage, symbol)
                        stop_loss = set_stop_loss(entry_price, side="SELL", stop_loss_percent=0.02)
                        take_profit = set_take_profit(entry_price, side="SELL", take_profit_percent=0.05)
                # Check stop loss and take profit conditions for BUY
                elif position == "BUY":
                    if current_price <= stop_loss:
                        profit = (current_price - entry_price) * leverage
                        total_profit += profit
                        balance += profit
                        log_message(f"Closed BUY at {current_price} (Stop Loss). Profit: {profit}")
                        close_position(symbol, "BUY")
                        position = None
                    elif current_price >= take_profit:
                        profit = (current_price - entry_price) * leverage
                        total_profit += profit
                        balance += profit
                        log_message(f"Closed BUY at {current_price} (Take Profit). Profit: {profit}")
                        close_position(symbol, "BUY")
                        position = None

                # Check stop loss and take profit conditions for SELL
                elif position == "SELL":
                    if current_price >= stop_loss:
                        profit = (entry_price - current_price) * leverage
                        total_profit += profit
                        balance += profit
                        log_message(f"Closed SELL at {current_price} (Stop Loss). Profit: {profit}")
                        close_position(symbol, "SELL")
                        position = None
                    elif current_price <= take_profit:
                        profit = (entry_price - current_price) * leverage
                        total_profit += profit
                        balance += profit
                        log_message(f"Closed SELL at {current_price} (Take Profit). Profit: {profit}")
                        close_position(symbol, "SELL")
                        position = None

                # Log the current balance and total profit
                log_message(f"Balance: {balance}, Total Profit: {total_profit}")

            except BinanceAPIException as e:
                log_message(f"Binance API error: {e.status_code} - {e.message}", level="ERROR")
                time.sleep(60)  # Add exponential backoff logic if needed
            except Exception as e:
                log_message(f"General error during trading: {str(e)}", level="ERROR")
                time.sleep(60)  # Wait before retrying to avoid flooding requests

            # Wait for 1 minute before fetching the next live data
            time.sleep(60)

    except Exception as e:
        log_message(f"Error: {e}")
        time.sleep(60)  # Wait before retrying after an error


# Inside live_trading.py
# Initialize global variable for funding rate fetch timing


def live_trading_loop(symbol, leverage, amount_in_usdt, model):
    try:
        log_message(f"Starting live trading for {symbol} with leverage {leverage} and amount {amount_in_usdt}")

        set_leverage(symbol=symbol, leverage=leverage)
        position_opened = False
        stop_loss = None
        take_profit = None
        position_side = None

        last_funding_rate_fetch_time = 0
        funding_rate_interval = 600  # 10 minutes in seconds

        while True:
            current_time = time.time()

            # Fetch funding rate every 5 minutes
            if current_time - last_funding_rate_fetch_time >= funding_rate_interval:
                funding_info = retry_with_backoff(get_funding_rate, symbol=symbol)
                if funding_info:
                    log_message(f"Funding info: {funding_info}")
                    last_funding_rate_fetch_time = current_time

            # Fetch live data with retry logic
            live_data = retry_with_backoff(fetch_live_data, symbol=symbol)
            if live_data is None:
                log_message(f"Error: Failed to fetch live data for {symbol} after retries.", level="ERROR")
                continue

            log_message(f"Fetched live data: {live_data}")

            if 'Close' not in live_data.columns:
                log_message(f"Error: 'Close' column missing in live data for {symbol}.", level="ERROR")
                continue

            live_data = preprocess_and_generate_signals(live_data)
            state = get_ppo_state(live_data)

            if state is None or len(state) == 0:
                log_message("Error: State is None or empty. Skipping this step.", level="ERROR")
                continue

            current_price = live_data['Close'].values[-1]
            log_message(f"Current Price: {current_price}, State: {state}")

            # If a position is open, check whether SL or TP is hit
            if position_opened:
                if stop_loss is not None and take_profit is not None:
                    # Check Stop Loss
                    if position_side == "BUY" and current_price <= stop_loss:
                        log_message(f"Stop Loss hit for Long position at {current_price}. Closing position.")
                        close_position(symbol, position_side)
                        position_opened = False  # Mark position as closed

                    elif position_side == "SELL" and current_price >= stop_loss:
                        log_message(f"Stop Loss hit for Short position at {current_price}. Closing position.")
                        close_position(symbol, position_side)
                        position_opened = False  # Mark position as closed

                    # Check Take Profit
                    elif position_side == "BUY" and current_price >= take_profit:
                        log_message(f"Take Profit hit for Long position at {current_price}. Closing position.")
                        close_position(symbol, position_side)
                        position_opened = False  # Mark position as closed

                    elif position_side == "SELL" and current_price <= take_profit:
                        log_message(f"Take Profit hit for Short position at {current_price}. Closing position.")
                        close_position(symbol, position_side)
                        position_opened = False  # Mark position as closed

                    # Cancel remaining SL/TP orders when one is hit
                    if not position_opened:
                        log_message(f"Cancelling any remaining orders (SL/TP) for {symbol}.")
                        client.futures_cancel_all_open_orders(symbol=symbol)

            # If no position is currently opened, proceed with trading decisions
            if not position_opened:
                # PPO model decides an action (buy, sell, hold)
                action = model.choose_action(state)
                log_message(f"Model Prediction: Action={action}, State={state}")

                # Execute the action: 0 -> Buy (Long), 1 -> Sell (Short), 2 -> Hold
                if action == 0:  # Buy/Long
                    log_message("Executing Long (Buy) Trade...")
                    execute_trade("BUY", amount_in_usdt, leverage, symbol)
                    entry_price = current_price
                    stop_loss = set_stop_loss(entry_price, "BUY", stop_loss_percent=0.02)
                    take_profit = set_take_profit(entry_price, "BUY", take_profit_percent=0.05)
                    log_message(f"Long trade with entry {entry_price}, Stop Loss: {stop_loss}, Take Profit: {take_profit}")
                    position_opened = True  # Mark position as opened
                    position_side = "BUY"  # Mark the position side as Buy

                elif action == 1:  # Sell/Short
                    log_message("Executing Short (Sell) Trade...")
                    execute_trade("SELL", amount_in_usdt, leverage, symbol)
                    entry_price = current_price
                    stop_loss = set_stop_loss(entry_price, "SELL", stop_loss_percent=0.02)
                    take_profit = set_take_profit(entry_price, "SELL", take_profit_percent=0.05)
                    log_message(f"Short trade with entry {entry_price}, Stop Loss: {stop_loss}, Take Profit: {take_profit}")
                    position_opened = True  # Mark position as opened
                    position_side = "SELL"  # Mark the position side as Sell

                else:
                    log_message("Holding Position, no trade executed.")

            time.sleep(60)  # Delay before the next fetch

    except Exception as e:
        log_message(f"Error during live trading: {str(e)}", level="ERROR")
