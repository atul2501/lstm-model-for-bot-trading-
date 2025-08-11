#model.py
import utils
import os
import numpy as np
import random
from collections import deque
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from indicators import get_indicators, get_funding_rate, preprocess_and_generate_signals, get_order_book_depth
from data_fetcher import fetch_live_data, fetch_historical_data
from utils import retry_with_backoff, log_message


# RL Agent Hyperparameters
EPISODES = 10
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

# PPO Agent class using the indicator data
class PPOAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.model = self._build_model()
        
        # Add the experience buffer for PPO
        self.experience_buffer = []  # Initialize an empty list to store experiences

    def store_experience(self, state, action, reward, next_state, done):
        # Append the experience to the buffer
        self.experience_buffer.append((state, action, reward, next_state, done))

    def _build_model(self):
        """Builds a neural network model for PPO with separate policy and value heads."""
        # Input layer
        input_layer = tf.keras.layers.Input(shape=(self.state_size,))
        
        # Shared layers
        shared = tf.keras.layers.Dense(128, activation='relu')(input_layer)
        shared = tf.keras.layers.Dense(128, activation='relu')(shared)
        
        # Policy head (action probabilities)
        policy = tf.keras.layers.Dense(64, activation='relu')(shared)
        policy = tf.keras.layers.Dense(self.action_size, activation='softmax', name='policy')(policy)
        
        # Value head (state value)
        value = tf.keras.layers.Dense(64, activation='relu')(shared)
        value = tf.keras.layers.Dense(1, activation=None, name='value')(value)
        
        # Create model with two outputs
        model = tf.keras.Model(inputs=input_layer, outputs=[policy, value])
        
        # Compile with custom loss (will be handled in training)
        model.compile(optimizer='adam')
        return model

    @classmethod
    def load(cls, model_path):
        model = tf.keras.models.load_model(model_path, compile=False)
        
        # Check the input and output shapes
        state_size = model.input_shape[-1]  # Ensure this matches the environment
        action_size = model.output_shape[-1]  # Ensure this matches the number of actions
        
        agent = cls(state_size, action_size)
        agent.model = model  # Assign the loaded model
        
        print(f"Loaded model input shape: {model.input_shape}, output shape: {model.output_shape}")
        
        return agent

    def choose_action(self, state):
        # Check the shape of the state and reshape it if necessary
        if len(state.shape) == 3 and state.shape[1] == 1:
            state = np.squeeze(state, axis=1)  # Squeeze the extra dimension
        
        # Ensure that the input shape is (1, 13)
        state = state.reshape(1, -1)

        # Predict the action
        probabilities = self.model.predict(state)
        action = np.argmax(probabilities[0])
        log_message(f"Predicted probabilities: {probabilities}, Selected action: {action}")
        return action




    def save(self, model_path):
        """Saves the trained model."""
        self.model.save(model_path)
        print(f"Model saved at {model_path}")



    def store_experience(self, state, action, reward, next_state, done):
        """Store live trading experiences."""
        self.experience_buffer.append((state, action, reward, next_state, done))


    def train(self, states, actions, rewards, next_states, dones):
        """Train the model using PPO."""

        # Convert states and other inputs to NumPy arrays and ensure proper shape
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        next_states = np.array(next_states)
        dones = np.array(dones)

        # Reshape states to remove extra dimensions if necessary
        if len(states.shape) == 3 and states.shape[1] == 1:  # Remove the extra 1 dimension
            states = np.squeeze(states, axis=1)

        # Ensure that states are of shape (batch_size, state_size)
        assert len(states.shape) == 2, f"Expected states shape (batch_size, state_size), but got {states.shape}"

        # Predict the old policy and values using the current model
        model_output = self.model.predict(states)

        # Check if the model output contains two values (policy and value)
        if isinstance(model_output, (list, tuple)) and len(model_output) == 2:
            old_policy, old_values = model_output
        else:
            log_message(f"Unexpected model output: {model_output}", level="ERROR")
            return

        # Compute advantages and target values
        advantages, target_values = self._compute_advantages(rewards, next_states, dones, old_values)

        # Training the model using PPO loss
        with tf.GradientTape() as tape:
            # Get the current policy and value from the model
            policy, value = self.model(states)

            # Gather action probabilities
            action_probs = tf.gather(policy, actions, batch_dims=1, axis=1)
            old_action_probs = tf.gather(old_policy, actions, batch_dims=1, axis=1)

            # Compute the PPO ratio
            ratio = action_probs / (old_action_probs + 1e-10)
            clipped_ratio = tf.clip_by_value(ratio, 1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO)

            # Compute the loss components
            policy_loss = -tf.reduce_mean(tf.minimum(ratio * advantages, clipped_ratio * advantages))
            value_loss = tf.reduce_mean((target_values - value) ** 2)
            entropy_loss = -tf.reduce_mean(policy * tf.math.log(policy + 1e-10))

            # Total loss
            loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy_loss

        # Compute gradients and apply them
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.model.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))





    def _compute_advantages(self, rewards, next_states, dones, values):
        """Calculate the advantages using GAE (Generalized Advantage Estimation)."""
        advantages = np.zeros_like(rewards)
        target_values = np.zeros_like(rewards)
        
        next_value = 0
        for t in range(len(rewards) - 1, -1, -1):
            if dones[t]:
                next_value = 0
            delta = rewards[t] + DISCOUNT_RATE * next_value - values[t]
            advantages[t] = delta + DISCOUNT_RATE * advantages[t + 1] if t < len(rewards) - 1 else delta
            target_values[t] = advantages[t] + values[t]
            next_value = values[t]

        return advantages, target_values

    def periodic_retrain(self):
        """Periodically retrain the model using the stored experiences."""
        if len(self.experience_buffer) >= BATCH_SIZE:
            states, actions, rewards, next_states, dones = zip(*self.experience_buffer)
            self.train(np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones))
            print("Retrained the model using live experiences.")
            self.experience_buffer.clear()


# Reward function based on trade outcomes
def calculate_reward(profit_or_loss, hit_stop_loss=False, transaction_cost=0.001):
    reward = profit_or_loss - transaction_cost  # Deduct transaction cost
    if hit_stop_loss:
        return -abs(reward) * 2  # Larger penalty for hitting stop-loss
    return reward


def prepare_data():
    symbol = 'BTCUSDT'  # Replace with your desired symbol
    df = fetch_live_data(symbol)
    # Further processing of df if necessary
    return df


# Main training loop with live trading and periodic retraining
def train_ppo_agent(symbol, model):
    """Training PPO agent with market data and live experiences for a specific token."""
    
    # Prompt the user to input the token name
    symbol = input("Enter the trading pair for training (e.g., BTCUSDT): ").strip().upper()

    state_size = 13  # Updated based on new indicators (13 features)
    action_size = 3  # Actions: buy, hold, sell

    # Check if a pre-trained model for the token exists, otherwise create a new agent
    model_path = f"ppo_trading_model_{symbol}.h5"
    if os.path.exists(model_path):
        print(f"Loading pre-trained model for {symbol}...")
        agent = PPOAgent.load(model_path)
    else:
        print(f"No pre-trained model found for {symbol}. Creating a new PPO agent.")
        agent = PPOAgent(state_size, action_size)

    for episode in range(EPISODES):
        states, actions, rewards, next_states, dones = [], [], [], [], []

        # Fetch data for the user-specified symbol
        data = fetch_historical_data(symbol)
        
        if data is None or data.empty:
            print(f"Skipping training: Data for {symbol} is empty or None.")
            continue  # Skip this episode

        # Step 1: Preprocess the data and calculate the signals
        data = preprocess_and_generate_signals(data)
        print(data.columns)  # Check if all necessary columns are present after processing

        # Step 2: Checking for missing columns
        selected_features = ['Close', 'Volume', 'RSI', 'EMA_21', 'EMA_50', 
                             'EMA_200', 'BB_Upper', 'BB_Lower', 'MACD', 'MACD_Signal']

        missing_columns = [col for col in selected_features if col not in data.columns]
        if missing_columns:
            print(f"Missing columns: {missing_columns}")
            continue  # Skip this episode if data is incomplete

        # Step 3: Fetch additional live data (funding rate and order book)
        for step in range(len(data) - 1):
            funding_rate = get_funding_rate(symbol)
            bid_depth, ask_depth = get_order_book_depth(symbol)

            # Handle None values for funding_rate and order book data
            if funding_rate is None or bid_depth is None or ask_depth is None:
                print(f"Skipping step {step}: Could not retrieve funding rate or order book data.")
                continue

            # Adding new features (funding rate and order book depth)
            current_state = [
                data['Close'].iloc[step],
                data['Volume'].iloc[step],
                data['RSI'].iloc[step],
                data['EMA_21'].iloc[step],
                data['EMA_50'].iloc[step],
                data['EMA_200'].iloc[step],
                data['BB_Upper'].iloc[step],
                data['BB_Lower'].iloc[step],
                data['MACD'].iloc[step],
                data['MACD_Signal'].iloc[step],
                funding_rate,
                bid_depth,
                ask_depth
            ]
            
            # Reshape the state and ensure it's the correct size
            state = np.array(current_state).reshape(1, -1)
            next_state = data[selected_features].iloc[step + 1].values.reshape(1, -1)

            # Check if the state size matches the expected state size
            if state.shape[1] != state_size:
                print(f"Skipping step {step}: Incorrect state size. Expected {state_size}, but got {state.shape[1]}")
                continue

            # PPO agent chooses action
            action = agent.choose_action(state)
            
            # Calculate reward (this can be improved based on actual profit/loss)
            reward = calculate_reward(profit_or_loss=1.0)  # Example reward function
            done = False

            # Store the experience for training
            agent.store_experience(state, action, reward, next_state, done)

            # Append to lists for batch training
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

        # Train the agent periodically
        if episode % RETRAIN_EVERY == 0:
            agent.periodic_retrain()

        # Save the model periodically
        if episode % 50 == 0:
            agent.model.save(f"ppo_model_episode_{episode}_{symbol}.keras")

        print(f"Episode {episode}/{EPISODES} completed for {symbol}.")
