#main.py
import time
import os
import numpy as np
import pandas as pd
from indicators import preprocess_and_generate_signals  # Import from indicators correctly
from model import PPOAgent, train_ppo_agent  # Ensure train_ppo_agent is imported
from data_fetcher import fetch_live_data, fetch_historical_data  # Fetch live data function
from trade_execution import execute_trade, close_position, set_stop_loss, set_take_profit, check_open_position_and_exit, set_leverage  # Trade execution functions
from config import EPISODES, BATCH_SIZE  # Hyperparameters and configurations
import logging
from live_trading import start_live_trading, live_trading_loop
from indicators import get_funding_rate
from indicators import get_order_book_depth
from live_trading import live_trading_loop
from model import PPOAgent  # Ensure correct import
from utils import retry_with_backoff, log_message


# Set up logging configuration
logging.basicConfig(filename='trading_bot.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

def log_message(message):
    """Logs a message to both console and log file."""
    print(f"Log: {message}")
    logging.info(message)


def manage_open_position(symbol, position_opened, position_side, entry_price, stop_loss, take_profit):
    """Check if stop loss or take profit conditions are met and close the position accordingly."""
    try:
        # Fetch the latest market data to compare with stop loss/take profit
        live_data = fetch_live_data(symbol)
        current_price = live_data['Close'].values[-1]

        if position_side == "BUY":
            if current_price <= stop_loss:
                log_message(f"Stop loss hit for Long position. Closing position at {current_price}")
                close_position(symbol, position_side)
                position_opened = False
            elif current_price >= take_profit:
                log_message(f"Take profit hit for Long position. Closing position at {current_price}")
                close_position(symbol, position_side)
                position_opened = False
        elif position_side == "SELL":
            if current_price >= stop_loss:
                log_message(f"Stop loss hit for Short position. Closing position at {current_price}")
                close_position(symbol, position_side)
                position_opened = False
            elif current_price <= take_profit:
                log_message(f"Take profit hit for Short position. Closing position at {current_price}")
                close_position(symbol, position_side)
                position_opened = False

        return position_opened  # Return the position status to update the loop

    except Exception as e:
        log_message(f"Error during position management: {e}")
        return position_opened  # Return the current status if an error occurs



def log_message(message, level="INFO"):
    """Logs messages with an optional level (INFO, ERROR, etc.)"""
    print(f"[{level}] {message}")

# main.py

if __name__ == "__main__":
    symbol = input("Enter the trading pair (e.g., BTCUSDT): ").strip().upper()
    leverage = float(input("Enter the leverage (e.g., 10 for 10x leverage): "))
    amount_in_usdt = float(input("Enter the amount in USDT: "))

    log_message(f"User inputs: symbol={symbol}, leverage={leverage}, amount_in_usdt={amount_in_usdt}")

    # Load or initialize the PPOAgent model
    model_path = f"ppo_model_{symbol}.keras"
    agent = None
    if os.path.exists(model_path):
        try:
            log_message(f"Loading model from {model_path}...")  # Added explicit logging
            agent = PPOAgent.load(model_path)
            log_message(f"Model for {symbol} loaded successfully from {model_path}.")
        except Exception as e:
            log_message(f"Error loading model for {symbol}: {e}", level="ERROR")
            print(f"Error loading model for {symbol}: {e}")
    else:
        log_message(f"No model found for {symbol}, initializing new PPO agent.")
        # Initialize a new PPO agent
        state_size = 13  # Updated to match the training function and utils
        action_size = 3  # Assuming three actions (buy, sell, hold)
        agent = PPOAgent(state_size, action_size)

        # Train the agent and save the model
        log_message(f"Training a new PPO agent for {symbol}...")
        train_ppo_agent(symbol, agent)
        agent.model.save(model_path)
        log_message(f"Model trained and saved successfully as {model_path}.")

    # Ensure agent is not None before live trading
    if agent is not None:
        try:
            log_message(f"Starting live trading for {symbol} with leverage {leverage} and amount {amount_in_usdt}")
            live_trading_loop(symbol, leverage, amount_in_usdt, agent)  # state will be created in live_trading_loop
        except Exception as e:
            log_message(f"An error occurred during live trading: {e}", level="ERROR")
            print(f"An error occurred during live trading: {e}")
    else:
        log_message(f"Failed to initialize or load the PPO agent for {symbol}.", level="ERROR")
