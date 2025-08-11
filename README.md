# PPO Trading Bot for Binance

A Proximal Policy Optimization (PPO) reinforcement learning trading bot for Binance Futures.

## ⚠️ Security Warning

**NEVER commit your API keys to version control!** The current config.py contains hardcoded API keys which is a security risk.

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables
Create a `.env` file in the project root:
```bash
BINANCE_API_KEY=your_api_key_here
BINANCE_API_SECRET=your_api_secret_here
```

Or set them in your shell:
```bash
export BINANCE_API_KEY="your_api_key_here"
export BINANCE_API_SECRET="your_api_secret_here"
```

### 3. API Key Setup
1. Go to Binance and create API keys with Futures trading permissions
2. Enable Futures trading in your Binance account
3. Set the environment variables above

## Usage

```bash
python main.py
```

The bot will prompt you for:
- Trading pair (e.g., BTCUSDT)
- Leverage (e.g., 10 for 10x)
- Amount in USDT

## Issues Fixed

1. ✅ Added missing `get_open_position_size()` function
2. ✅ Fixed model architecture for proper PPO implementation
3. ✅ Added missing imports (pandas, client)
4. ✅ Standardized state size to 13 features
5. ✅ Added environment variable support for API keys
6. ✅ Created requirements.txt and README

## Current Issues to Address

1. **API Key Security**: Remove hardcoded keys from config.py
2. **Error Handling**: Add more robust error handling for API calls
3. **Rate Limiting**: Implement proper rate limiting for Binance API
4. **Testing**: Add unit tests before live trading
5. **Backtesting**: Implement backtesting before live trading

## Risk Disclaimer

This is experimental software. Trading cryptocurrencies involves significant risk. Only trade with money you can afford to lose. The authors are not responsible for any financial losses.

## Features

- PPO reinforcement learning algorithm
- Technical indicators (RSI, EMA, Bollinger Bands, MACD)
- Order book depth analysis
- Funding rate consideration
- Stop-loss and take-profit management
- Live trading on Binance Futures 