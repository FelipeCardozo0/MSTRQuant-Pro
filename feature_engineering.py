"""
Feature Engineering Module for MSTR Derivatives Pricing Model
Creates sophisticated features for ML model training
"""

import pandas as pd
import numpy as np
import ta
from scipy import stats
from sklearn.preprocessing import StandardScaler, RobustScaler
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_names = []
        
    def create_price_features(self, stock_data):
        """Create price-based features"""
        features = pd.DataFrame(index=stock_data.index)
        
        # Basic price features
        features['Price'] = stock_data['Close']
        features['High'] = stock_data['High']
        features['Low'] = stock_data['Low']
        features['Volume'] = stock_data['Volume']
        
        # Price ratios and spreads
        features['HL_Ratio'] = stock_data['High'] / stock_data['Low']
        features['OC_Ratio'] = stock_data['Open'] / stock_data['Close']
        features['Price_Range'] = (stock_data['High'] - stock_data['Low']) / stock_data['Close']
        
        # Moving averages
        for window in [5, 10, 20, 50, 100]:
            features[f'MA_{window}'] = stock_data['Close'].rolling(window=window).mean()
            features[f'Price_MA_{window}_Ratio'] = stock_data['Close'] / features[f'MA_{window}']
        
        # Price momentum
        for period in [1, 3, 5, 10, 20]:
            features[f'Return_{period}d'] = stock_data['Close'].pct_change(period)
            features[f'Price_Change_{period}d'] = (stock_data['Close'] - stock_data['Close'].shift(period)) / stock_data['Close'].shift(period)
        
        return features
    
    def create_volatility_features(self, stock_data):
        """Create volatility-based features"""
        features = pd.DataFrame(index=stock_data.index)
        
        returns = stock_data['Close'].pct_change()
        
        # Historical volatility with different windows
        for window in [5, 10, 20, 30, 60]:
            features[f'Volatility_{window}d'] = returns.rolling(window=window).std() * np.sqrt(252)
            features[f'Volatility_{window}d_MA'] = features[f'Volatility_{window}d'].rolling(window=5).mean()
        
        # Parkinson volatility (using high-low)
        for window in [10, 20, 30]:
            hl_ratio = np.log(stock_data['High'] / stock_data['Low'])
            features[f'Parkinson_Vol_{window}d'] = np.sqrt(
                hl_ratio.rolling(window=window).apply(lambda x: np.sum(x**2) / len(x)) * 252 / (4 * np.log(2))
            )
        
        # Garman-Klass volatility
        for window in [10, 20, 30]:
            hl = np.log(stock_data['High'] / stock_data['Low'])
            co = np.log(stock_data['Close'] / stock_data['Open'])
            features[f'GK_Vol_{window}d'] = np.sqrt(
                (0.5 * hl**2 - (2*np.log(2) - 1) * co**2).rolling(window=window).mean() * 252
            )
        
        # Volatility of volatility
        for window in [20, 30]:
            vol = returns.rolling(window=10).std()
            features[f'Vol_of_Vol_{window}d'] = vol.rolling(window=window).std()
        
        return features
    
    def create_technical_indicators(self, stock_data):
        """Create technical analysis features"""
        features = pd.DataFrame(index=stock_data.index)
        
        # RSI
        features['RSI_14'] = ta.momentum.RSIIndicator(stock_data['Close'], window=14).rsi()
        features['RSI_30'] = ta.momentum.RSIIndicator(stock_data['Close'], window=30).rsi()
        
        # MACD
        macd = ta.trend.MACD(stock_data['Close'])
        features['MACD'] = macd.macd()
        features['MACD_Signal'] = macd.macd_signal()
        features['MACD_Histogram'] = macd.macd_diff()
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(stock_data['Close'], window=20)
        features['BB_Upper'] = bb.bollinger_hband()
        features['BB_Lower'] = bb.bollinger_lband()
        features['BB_Width'] = (features['BB_Upper'] - features['BB_Lower']) / stock_data['Close']
        features['BB_Position'] = (stock_data['Close'] - features['BB_Lower']) / (features['BB_Upper'] - features['BB_Lower'])
        
        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(stock_data['High'], stock_data['Low'], stock_data['Close'])
        features['Stoch_K'] = stoch.stoch()
        features['Stoch_D'] = stoch.stoch_signal()
        
        # Average True Range
        features['ATR_14'] = ta.volatility.AverageTrueRange(stock_data['High'], stock_data['Low'], stock_data['Close'], window=14).average_true_range()
        features['ATR_Ratio'] = features['ATR_14'] / stock_data['Close']
        
        # Volume indicators
        features['Volume_SMA_10'] = stock_data['Volume'].rolling(window=10).mean()
        features['Volume_Ratio'] = stock_data['Volume'] / features['Volume_SMA_10']
        features['OBV'] = ta.volume.OnBalanceVolumeIndicator(stock_data['Close'], stock_data['Volume']).on_balance_volume()
        
        # Commodity Channel Index
        features['CCI_20'] = ta.trend.CCIIndicator(stock_data['High'], stock_data['Low'], stock_data['Close'], window=20).cci()
        
        # Williams %R
        features['Williams_R'] = ta.momentum.WilliamsRIndicator(stock_data['High'], stock_data['Low'], stock_data['Close']).williams_r()
        
        return features
    
    def create_options_features(self, options_data, stock_features):
        """Create options-specific features"""
        features = []
        
        for _, option in options_data.iterrows():
            feature_dict = {}
            
            # Basic option features (REMOVE direct mathematical relationships)
            # REMOVED: Strike (75.74% correlation - direct mathematical input)
            # REMOVED: Stock_Price (direct pricing input)
            # REMOVED: Moneyness (S/K ratio - mathematical relationship)
            
            # Keep only non-mathematical features
            feature_dict['Time_to_Expiration'] = option['Time_to_Expiration']
            feature_dict['Option_Price'] = option['Option_Price']
            feature_dict['Type'] = 1 if option['Type'] == 'call' else 0
            feature_dict['Historical_Vol'] = option['Historical_Vol']
            feature_dict['Risk_Free_Rate'] = option['Risk_Free_Rate']
            
            # Transform mathematical relationships into categorical/regime features
            moneyness = option['Stock_Price'] / option['Strike']
            strike_price = option['Strike']
            stock_price = option['Stock_Price']
            
            # Transform mathematical relationships into market regime features
            # Instead of direct moneyness, use categorical market regimes
            
            # Volatility regime features (market-based)
            feature_dict['Vol_Ratio'] = option['Historical_Vol'] / 0.25  # Normalized to typical vol
            feature_dict['Vol_Rank'] = min(option['Historical_Vol'] / 1.0, 1.0)  # Vol rank proxy
            feature_dict['High_Vol_Regime'] = 1 if option['Historical_Vol'] > 0.6 else 0
            feature_dict['Low_Vol_Regime'] = 1 if option['Historical_Vol'] < 0.3 else 0
            
            # Option positioning categories (remove exact mathematical relationships)
            feature_dict['Is_ITM'] = 1 if ((option['Type'] == 'call' and moneyness > 1) or 
                                         (option['Type'] == 'put' and moneyness < 1)) else 0
            feature_dict['Is_ATM'] = 1 if abs(moneyness - 1.0) < 0.05 else 0
            feature_dict['Is_OTM'] = 1 if ((option['Type'] == 'call' and moneyness < 1) or 
                                         (option['Type'] == 'put' and moneyness > 1)) else 0
            feature_dict['Is_Deep_OTM'] = 1 if abs(moneyness - 1.0) > 0.15 else 0
            
            # Time regime categories (not exact time values)
            feature_dict['Is_Short_Term'] = 1 if option['Time_to_Expiration'] < 0.08 else 0  # < 30 days
            feature_dict['Is_Medium_Term'] = 1 if 0.08 <= option['Time_to_Expiration'] < 0.25 else 0  # 30-90 days
            feature_dict['Is_Long_Term'] = 1 if option['Time_to_Expiration'] >= 0.25 else 0  # > 90 days
            
            # Price level regimes (not exact prices)
            feature_dict['High_Price_Regime'] = 1 if stock_price > 200 else 0  # MSTR high price regime
            feature_dict['Low_Price_Regime'] = 1 if stock_price < 100 else 0   # MSTR low price regime
            feature_dict['Strike_Tier'] = min(int(strike_price / 50), 10)  # Strike tier (0-10)
            
            # Remove exact mathematical relationships
            # REMOVED: Log_Moneyness (mathematical transformation)
            # REMOVED: Strike_Distance (direct mathematical relationship)  
            # REMOVED: Time_Decay_Factor (mathematical formula)
            # REMOVED: Price_Strike_Ratio (direct mathematical relationship)
            
            # Add stock features for the corresponding date
            option_date = option['Date']
            
            # Add market context features
            feature_dict['Days_To_Weekend'] = (4 - option_date.weekday()) if option_date.weekday() < 4 else 0
            feature_dict['Is_Month_End'] = 1 if option_date.day > 25 else 0
            feature_dict['Quarter_Progress'] = (option_date.month % 3) / 3.0
            
            # Volatility environment features
            if 'Historical_Vol' in feature_dict:
                vol = feature_dict['Historical_Vol']
                feature_dict['High_Vol_Env'] = 1 if vol > 0.5 else 0  # High vol environment
                feature_dict['Low_Vol_Env'] = 1 if vol < 0.2 else 0   # Low vol environment
                feature_dict['Vol_Decile'] = min(int(vol * 10), 9)    # Vol decile (0-9)
            if option_date in stock_features.index:
                stock_row = stock_features.loc[option_date]
                # Only add key stock features to avoid overfitting
                key_features = ['Price', 'Volume_Ratio', 'RSI_14', 'Volatility_20d', 
                              'BB_Position', 'ATR_Ratio', 'MACD', 'Vol_Regime_20d']
                for col in stock_row.index:
                    if col in key_features and not pd.isna(stock_row[col]):
                        feature_dict[f'Stock_{col}'] = stock_row[col]
            
            features.append(feature_dict)
        
        return pd.DataFrame(features)
    
    def create_pattern_features(self, stock_data, lookback_periods=[5, 10, 20]):
        """Create pattern-based features"""
        features = pd.DataFrame(index=stock_data.index)
        
        returns = stock_data['Close'].pct_change()
        
        # Trend features
        for period in lookback_periods:
            # Linear trend
            def calculate_trend(series):
                if len(series) < period:
                    return np.nan
                x = np.arange(len(series))
                slope, _, r_value, _, _ = stats.linregress(x, series)
                return slope, r_value**2
            
            trend_data = stock_data['Close'].rolling(window=period).apply(
                lambda x: calculate_trend(x)[0] if len(x) == period else np.nan, raw=False
            )
            r_squared_data = stock_data['Close'].rolling(window=period).apply(
                lambda x: calculate_trend(x)[1] if len(x) == period else np.nan, raw=False
            )
            
            features[f'Trend_Slope_{period}d'] = trend_data
            features[f'Trend_R2_{period}d'] = r_squared_data
            
            # Momentum patterns
            features[f'Momentum_{period}d'] = stock_data['Close'] / stock_data['Close'].shift(period) - 1
            features[f'Mean_Reversion_{period}d'] = (stock_data['Close'] - stock_data['Close'].rolling(window=period).mean()) / stock_data['Close'].rolling(window=period).std()
            
            # Volatility clustering
            vol_series = returns.rolling(window=period).std()
            features[f'Vol_Clustering_{period}d'] = vol_series / vol_series.shift(period)
            
            # Return distribution features
            features[f'Skewness_{period}d'] = returns.rolling(window=period).skew()
            features[f'Kurtosis_{period}d'] = returns.rolling(window=period).kurt()
            
        # Support and resistance levels
        for window in [20, 50]:
            rolling_max = stock_data['High'].rolling(window=window).max()
            rolling_min = stock_data['Low'].rolling(window=window).min()
            
            features[f'Resistance_Distance_{window}d'] = (rolling_max - stock_data['Close']) / stock_data['Close']
            features[f'Support_Distance_{window}d'] = (stock_data['Close'] - rolling_min) / stock_data['Close']
            features[f'Range_Position_{window}d'] = (stock_data['Close'] - rolling_min) / (rolling_max - rolling_min)
        
        # Fractal patterns (simplified)
        def find_peaks_valleys(series, window=5):
            peaks = []
            valleys = []
            for i in range(window, len(series) - window):
                if all(series.iloc[i] >= series.iloc[j] for j in range(i-window, i+window+1) if j != i):
                    peaks.append(i)
                elif all(series.iloc[i] <= series.iloc[j] for j in range(i-window, i+window+1) if j != i):
                    valleys.append(i)
            return peaks, valleys
        
        # Market microstructure features
        features['Price_Impact'] = abs(returns) / (stock_data['Volume'] / stock_data['Volume'].rolling(window=20).mean())
        features['Bid_Ask_Proxy'] = (stock_data['High'] - stock_data['Low']) / stock_data['Close']
        
        # Additional volatility regime features
        for window in [5, 10, 20]:
            vol_series = returns.rolling(window=window).std()
            features[f'Vol_Regime_{window}d'] = (vol_series > vol_series.rolling(window=60).quantile(0.75)).astype(int)
            features[f'Vol_Spike_{window}d'] = (vol_series > vol_series.rolling(window=60).quantile(0.9)).astype(int)
        
        # Price momentum regimes
        for window in [10, 20]:
            momentum = stock_data['Close'] / stock_data['Close'].shift(window) - 1
            features[f'Strong_Momentum_{window}d'] = (abs(momentum) > 0.1).astype(int)
            features[f'Momentum_Direction_{window}d'] = np.sign(momentum)
        
        return features
    
    def engineer_features(self, stock_data, options_data=None, market_data=None):
        """Main feature engineering pipeline"""
        print("Starting feature engineering...")
        
        # Create different types of features
        price_features = self.create_price_features(stock_data)
        vol_features = self.create_volatility_features(stock_data)
        technical_features = self.create_technical_indicators(stock_data)
        pattern_features = self.create_pattern_features(stock_data)
        
        # Combine stock features
        stock_features = pd.concat([price_features, vol_features, technical_features, pattern_features], axis=1)
        
        # Add market data if available
        if market_data is not None and not market_data.empty:
            stock_features = pd.concat([stock_features, market_data], axis=1)
        
        # Remove rows with too many NaN values
        stock_features = stock_features.dropna(thresh=int(0.7 * len(stock_features.columns)))
        
        print(f"Created {len(stock_features.columns)} stock features")
        
        # Create options features if options data is provided
        if options_data is not None:
            options_features = self.create_options_features(options_data, stock_features)
            print(f"Created options dataset with {len(options_features.columns)} features")
            return stock_features, options_features
        
        return stock_features, None
    
    def prepare_ml_features(self, features_df, target_column='Option_Price', test_size=0.2):
        """Prepare features for ML training"""
        print("Preparing features for ML training...")
        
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
        
        # Remove highly correlated features
        correlation_matrix = X.corr().abs()
        upper_triangle = correlation_matrix.where(
            np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        )
        high_corr_features = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.95)]
        X = X.drop(columns=high_corr_features)
        
        print(f"Removed {len(high_corr_features)} highly correlated features")
        print(f"Final feature set: {X.shape[1]} features, {X.shape[0]} samples")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        return X, y
    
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

if __name__ == "__main__":
    # Test feature engineering
    from data_collector import MSTRDataCollector
    
    collector = MSTRDataCollector()
    stock_data = collector.fetch_stock_data()
    options_data = collector.generate_synthetic_options_data()
    market_data = collector.get_market_data()
    
    engineer = FeatureEngineer()
    stock_features, options_features = engineer.engineer_features(stock_data, options_data, market_data)
    
    print(f"Stock features shape: {stock_features.shape}")
    print(f"Options features shape: {options_features.shape}")
    
    # Prepare for ML
    X, y = engineer.prepare_ml_features(options_features)
    print(f"ML-ready features: {X.shape}, Target: {y.shape}")
    
    print("Feature engineering completed successfully!")
