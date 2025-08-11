# utils.py
import datetime
import logging
import time
from binance.exceptions import BinanceAPIException
import numpy as np

# Set up logging configuration
logging.basicConfig(
    filename="trading_bot.log",
    level=logging.DEBUG,  # You can adjust this level to INFO, WARNING, etc.
    format="%(asctime)s [%(levelname)s] %(message)s"
)

def log_message(message, level="INFO"):
    """
    Log messages with a specified log level.
    Levels: INFO, WARNING, ERROR, DEBUG
    Parameters:
    - message (str): The message to log.
    - level (str): The level of the log message. Defaults to INFO.
    """
    log_levels = {
        "INFO": logging.info,
        "WARNING": logging.warning,
        "ERROR": logging.error,
        "DEBUG": logging.debug
    }

    # Log the message using the appropriate log level
    log_function = log_levels.get(level.upper(), logging.info)
    log_function(message)

def convert_timestamp(timestamp):
    """
    Convert a UNIX timestamp to a human-readable format (YYYY-MM-DD HH:MM:SS).
    
    Parameters:
    - timestamp (int): The UNIX timestamp to convert.
    
    Returns:
    - str: A human-readable date-time string or None if the timestamp is invalid.
    """
    try:
        dt_object = datetime.datetime.fromtimestamp(int(timestamp))
        return dt_object.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        log_message(f"Error converting timestamp: {e}", level="ERROR")
        return None  # Return None instead of a string to indicate failure


def retry_with_backoff(func, max_attempts=5, base_delay=1, max_delay=60, *args, **kwargs):
    attempts = 0
    while attempts < max_attempts:
        try:
            return func(*args, **kwargs)  # Attempt the function
        except BinanceAPIException as e:
            attempts += 1
            delay = min(base_delay * (2 ** (attempts - 1)), max_delay)  # Exponential backoff
            print(f"Binance API error: {e.status_code} - {e.message}. Retrying in {delay} seconds...")
            time.sleep(delay)
        except Exception as e:
            print(f"General error: {str(e)}. Retrying in {base_delay} seconds...")
            time.sleep(base_delay)
    print("Max retry attempts reached. Giving up.")
    return None

# utils.py
def get_ppo_state(df):
    """Convert the preprocessed live data into a state for the PPO agent."""
    try:
        # Get the latest row of data
        latest = df.iloc[-1]
        
        # Create state with 13 features (matching the training function)
        state = [
            latest['Close'],
            latest['Volume'],
            latest['RSI'],
            latest['EMA_21'],
            latest['EMA_50'],
            latest['EMA_200'],
            latest['BB_Upper'],
            latest['BB_Lower'],
            latest['MACD'],
            latest['MACD_Signal'],
            0.0,  # Placeholder for funding_rate (will be updated in live trading)
            0.0,  # Placeholder for bid_depth (will be updated in live trading)
            0.0   # Placeholder for ask_depth (will be updated in live trading)
        ]
        return np.array(state)
    except Exception as e:
        log_message(f"Error creating PPO state: {e}", level="ERROR")
        return None

