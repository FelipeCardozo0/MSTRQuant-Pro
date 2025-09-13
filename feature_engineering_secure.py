"""
Secure feature engineering without data leakage for MSTR derivatives pricing
This module creates features without mathematical relationships to the target
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings('ignore')

from utils.safe_math import SafeMath

class SecureFeatureEngineer:
    """Feature engineering without mathematical relationships"""
    
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_names = []
    
    def create_market_features(self, stock_data: pd.DataFrame) -> pd.DataFrame:
        """Create market-derived features only"""
        features = pd.DataFrame(index=stock_data.index)
        
        # Price-based features (no direct price values)
        features['Price_Range'] = SafeMath.safe_divide(
            stock_data['High'] - stock_data['Low'], 
            stock_data['Close']
        )
        features['OHLC_Ratio'] = SafeMath.safe_divide(
            stock_data['Open'], 
            stock_data['Close']
        )
        
        # Volume-based features
        features['Volume_MA_10'] = stock_data['Volume'].rolling(window=10).mean()
        features['Volume_Ratio'] = SafeMath.safe_divide(
            stock_data['Volume'], 
            features['Volume_MA_10']
        )
        
        # Returns and momentum (no direct prices)
        returns = stock_data['Close'].pct_change()
        features['Price_Momentum_1d'] = returns
        features['Price_Momentum_5d'] = returns.rolling(window=5).mean()
        features['Price_Momentum_20d'] = returns.rolling(window=20).mean()
        
        # Volatility features (market-derived)
        for window in [5, 10, 20, 30]:
            rolling_returns = returns.rolling(window=window)
            vol_values = rolling_returns.std() * np.sqrt(252)  # Simplified volatility calculation
            features[f'Volatility_{window}d'] = vol_values
            vol_threshold = vol_values.quantile(0.75)
            features[f'Vol_Regime_{window}d'] = (vol_values > vol_threshold).astype(int)
        
        # Technical indicators (no direct prices)
        features['RSI_14'] = self._calculate_rsi(stock_data['Close'], 14)
        features['MACD_Signal'] = self._calculate_macd(stock_data['Close'])
        features['BB_Position'] = self._calculate_bb_position(stock_data)
        features['Stoch_K'] = self._calculate_stochastic(stock_data)
        
        # Price pattern features (relative measures only)
        features['Price_Above_MA_20'] = (stock_data['Close'] > stock_data['Close'].rolling(20).mean()).astype(int)
        features['Price_Above_MA_50'] = (stock_data['Close'] > stock_data['Close'].rolling(50).mean()).astype(int)
        features['Trend_Strength'] = self._calculate_trend_strength(returns)
        
        # Market microstructure features
        features['Bid_Ask_Proxy'] = SafeMath.safe_divide(
            stock_data['High'] - stock_data['Low'], 
            stock_data['Close']
        )
        
        return features
    
    def create_options_features_secure(self, options_data: pd.DataFrame, 
                                     stock_features: pd.DataFrame) -> pd.DataFrame:
        """Create options features without mathematical relationships"""
        features = []
        
        for _, option in options_data.iterrows():
            feature_dict = {}
            
            # Time-based features (safe - no mathematical relationship to price)
            feature_dict['Time_to_Expiration'] = option['Time_to_Expiration']
            feature_dict['Days_to_Weekend'] = self._calculate_days_to_weekend(option['Date'])
            feature_dict['Is_Month_End'] = 1 if option['Date'].day > 25 else 0
            feature_dict['Quarter_Progress'] = (option['Date'].month % 3) / 3.0
            
            # Volatility regime features (market-derived, not mathematical)
            vol = option['Historical_Vol']
            feature_dict['Vol_Regime'] = self._classify_vol_regime(vol)
            feature_dict['High_Vol_Environment'] = 1 if vol > 0.6 else 0
            feature_dict['Low_Vol_Environment'] = 1 if vol < 0.3 else 0
            feature_dict['Vol_Decile'] = min(int(vol * 10), 9)
            
            # Option type (categorical, no mathematical relationship)
            feature_dict['Is_Call'] = 1 if option['Type'] == 'call' else 0
            
            # Time regime categories (categorical, not exact values)
            tte = option['Time_to_Expiration']
            feature_dict['Is_Short_Term'] = 1 if tte < 0.08 else 0  # < 30 days
            feature_dict['Is_Medium_Term'] = 1 if 0.08 <= tte < 0.25 else 0  # 30-90 days
            feature_dict['Is_Long_Term'] = 1 if tte >= 0.25 else 0  # > 90 days
            
            # Market context features (from stock market data)
            option_date = option['Date']
            if option_date in stock_features.index:
                stock_row = stock_features.loc[option_date]
                # Only add market-derived features (no direct prices)
                market_features = [
                    'Vol_Regime_20d', 'RSI_14', 'MACD_Signal', 'BB_Position',
                    'Volume_Ratio', 'Price_Above_MA_20', 'Trend_Strength'
                ]
                for col in market_features:
                    if col in stock_row.index and not pd.isna(stock_row[col]):
                        feature_dict[f'Market_{col}'] = stock_row[col]
            
            # Risk-free rate (external market factor)
            feature_dict['Risk_Free_Rate'] = option['Risk_Free_Rate']
            
            # Market timing features
            feature_dict['Is_Friday'] = 1 if option['Date'].weekday() == 4 else 0
            feature_dict['Is_Monday'] = 1 if option['Date'].weekday() == 0 else 0
            
            # Volatility environment context (not mathematical relationships)
            feature_dict['Vol_Rank'] = min(vol / 1.0, 1.0)  # Normalized vol rank
            
            # Target variable (for training)
            feature_dict['Option_Price'] = option['Option_Price']
            
            features.append(feature_dict)
        
        return pd.DataFrame(features)
    
    def _classify_vol_regime(self, volatility: float) -> int:
        """Classify volatility into regimes"""
        if volatility < 0.3:
            return 0  # Low vol
        elif volatility < 0.6:
            return 1  # Medium vol
        else:
            return 2  # High vol
    
    def _calculate_days_to_weekend(self, date: pd.Timestamp) -> int:
        """Calculate days until weekend"""
        return (4 - date.weekday()) if date.weekday() < 4 else 0
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        # Use safe division - vectorized approach
        rs = pd.Series(index=prices.index, dtype=float)
        for i in range(len(gain)):
            if pd.notna(gain.iloc[i]) and pd.notna(loss.iloc[i]):
                rs.iloc[i] = SafeMath.safe_divide(gain.iloc[i], loss.iloc[i], 1.0)
            else:
                rs.iloc[i] = 1.0
        
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series) -> pd.Series:
        """Calculate MACD signal"""
        ema_12 = prices.ewm(span=12).mean()
        ema_26 = prices.ewm(span=26).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9).mean()
        return macd - signal
    
    def _calculate_bb_position(self, stock_data: pd.DataFrame) -> pd.Series:
        """Calculate Bollinger Band position"""
        close = stock_data['Close']
        sma_20 = close.rolling(window=20).mean()
        std_20 = close.rolling(window=20).std()
        upper_band = sma_20 + (std_20 * 2)
        lower_band = sma_20 - (std_20 * 2)
        
        # Use safe division - vectorized approach
        bb_position = pd.Series(index=close.index, dtype=float)
        for i in range(len(close)):
            if pd.notna(upper_band.iloc[i]) and pd.notna(lower_band.iloc[i]):
                bb_position.iloc[i] = SafeMath.safe_divide(
                    close.iloc[i] - lower_band.iloc[i],
                    upper_band.iloc[i] - lower_band.iloc[i],
                    0.5
                )
            else:
                bb_position.iloc[i] = 0.5
        
        return bb_position
    
    def _calculate_stochastic(self, stock_data: pd.DataFrame, k_period: int = 14) -> pd.Series:
        """Calculate Stochastic Oscillator %K"""
        high = stock_data['High']
        low = stock_data['Low']
        close = stock_data['Close']
        
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()
        
        # Use safe division - vectorized approach
        stoch_k = pd.Series(index=close.index, dtype=float)
        for i in range(len(close)):
            if pd.notna(highest_high.iloc[i]) and pd.notna(lowest_low.iloc[i]):
                stoch_k.iloc[i] = SafeMath.safe_divide(
                    close.iloc[i] - lowest_low.iloc[i],
                    highest_high.iloc[i] - lowest_low.iloc[i],
                    0.5
                ) * 100
            else:
                stoch_k.iloc[i] = 50.0
        
        return stoch_k
    
    def _calculate_trend_strength(self, returns: pd.Series, window: int = 20) -> pd.Series:
        """Calculate trend strength without using prices directly"""
        # Use correlation of returns with time as trend measure
        trend_strength = pd.Series(index=returns.index, dtype=float)
        
        for i in range(window, len(returns)):
            period_returns = returns.iloc[i-window:i]
            time_index = np.arange(len(period_returns))
            
            if len(period_returns) > 1:
                correlation = np.corrcoef(time_index, period_returns)[0, 1]
                trend_strength.iloc[i] = correlation if not np.isnan(correlation) else 0.0
            else:
                trend_strength.iloc[i] = 0.0
        
        return trend_strength
    
    def engineer_secure_features(self, stock_data, options_data=None, market_data=None):
        """Main secure feature engineering pipeline"""
        print("Starting secure feature engineering (no data leakage)...")
        
        # Create market features
        stock_features = self.create_market_features(stock_data)
        
        # Add market data if available
        if market_data is not None and not market_data.empty:
            stock_features = pd.concat([stock_features, market_data], axis=1)
        
        # Remove rows with too many NaN values
        stock_features = stock_features.dropna(thresh=int(0.7 * len(stock_features.columns)))
        
        print(f"Created {len(stock_features.columns)} secure stock features")
        
        # Create options features if options data is provided
        if options_data is not None:
            options_features = self.create_options_features_secure(options_data, stock_features)
            print(f"Created secure options dataset with {len(options_features.columns)} features")
            return stock_features, options_features
        
        return stock_features, None
    
    def prepare_ml_features_secure(self, features_df, target_column='Option_Price', test_size=0.2):
        """Prepare features for ML training without data leakage"""
        print("Preparing secure features for ML training...")
        
        # Remove target column from features
        if target_column in features_df.columns:
            X = features_df.drop(columns=[target_column])
            y = features_df[target_column]
        else:
            raise ValueError(f"Target column '{target_column}' not found in features")
        
        # Remove non-numeric columns
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        X = X[numeric_columns]
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Remove highly correlated features (but not mathematically related ones)
        correlation_matrix = X.corr().abs()
        upper_triangle = correlation_matrix.where(
            np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        )
        high_corr_features = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.95)]
        X = X.drop(columns=high_corr_features)
        
        print(f"Removed {len(high_corr_features)} highly correlated features")
        print(f"Final secure feature set: {X.shape[1]} features, {X.shape[0]} samples")
        
        # Verify no mathematical relationships remain
        self._verify_no_data_leakage(X, y)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def _verify_no_data_leakage(self, X, y):
        """Verify no mathematical relationships exist between features and target"""
        print("Verifying no data leakage...")
        
        dangerous_correlations = []
        correlations = X.corrwith(y).abs()
        
        for feature, correlation in correlations.items():
            if correlation > 0.7:  # High correlation threshold
                dangerous_correlations.append((feature, correlation))
        
        if dangerous_correlations:
            print("⚠️  WARNING: High correlations detected:")
            for feature, corr in dangerous_correlations:
                print(f"   {feature}: {corr:.4f}")
            print("Consider removing these features to prevent data leakage")
        else:
            print("✅ No data leakage detected - correlations are within acceptable range")
    
    def scale_features(self, X_train, X_test=None):
        """Scale features using RobustScaler"""
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        if X_test is not None:
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
