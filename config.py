# config.py
import os

# Binance API Credentials (use environment variables for security)
api_key = os.getenv("BINANCE_API_KEY", "bmsZwgz6E7YGMQDvKne83VI2qfvezXXEoIRv1xNDXuESQmwEQ4TIRuP5kIfJd1Fi")
api_secret = os.getenv("BINANCE_API_SECRET", "OySCtBcBcUWDfNmE61s3uCJjZ2lBYvaIEI1QRH94jr64abseNcEnlA3tFRxGD18k")

# Base URL for Binance USDⓂ-Margined Futures API
base_url = "https://fapi.binance.com"

# Binance client setup
from binance.client import Client
client = Client(api_key, api_secret)

# RL Agent Hyperparameters
EPISODES = 50
LEARNING_RATE = 0.0003
DISCOUNT_RATE = 0.95
EXPLORATION_MAX = 1.0
EXPLORATION_MIN = 0.01
EXPLORATION_DECAY = 0.995
BATCH_SIZE = 16
CLIP_RATIO = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
RETRAIN_EVERY = 50  # Retrain model every 50 episodes
