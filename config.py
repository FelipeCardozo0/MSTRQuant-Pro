"""
Configuration file for MSTR Derivatives Pricing ML Model
"""

import os
from datetime import datetime, timedelta

# Stock Configuration
TICKER = "MSTR"
COMPANY_NAME = "MicroStrategy"

# Data Collection Settings
START_DATE = "2020-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")
DATA_INTERVAL = "1d"  # Daily data

# Model Training Settings
N_TRAINING_ITERATIONS = 5
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
RANDOM_STATE = 42

# Feature Engineering
LOOKBACK_PERIODS = [5, 10, 20, 50]
VOLATILITY_WINDOWS = [10, 20, 30]
TECHNICAL_INDICATORS = True

# Model Parameters
NEURAL_NETWORK_PARAMS = {
    'hidden_layers': [128, 64, 32],
    'dropout_rate': 0.3,
    'learning_rate': 0.001,
    'epochs': 100,
    'batch_size': 32,
    'early_stopping_patience': 15
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': RANDOM_STATE
}

XGBOOST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE
}

# Options Pricing Parameters
RISK_FREE_RATE = 0.05  # 5% annual risk-free rate
DIVIDEND_YIELD = 0.0   # MSTR doesn't pay dividends

# Output Settings
RESULTS_DIR = "results"
MODELS_DIR = "models"
PLOTS_DIR = "plots"

# Create directories if they don't exist
for directory in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(directory, exist_ok=True)
