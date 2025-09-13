"""
Pattern Analysis Module for MSTR Derivatives Pricing
Analyzes trading patterns, volatility regimes, and market behavior specific to MicroStrategy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class MSTRPatternAnalyzer:
    def __init__(self, stock_data, options_data=None):
        self.stock_data = stock_data.copy()
        self.options_data = options_data.copy() if options_data is not None else None
        self.pattern_metrics = {}
        self.volatility_regimes = None
        self.trend_patterns = None
        self.correlation_patterns = None
        
    def analyze_price_patterns(self):
        """Analyze price movement patterns specific to MSTR"""
        print("Analyzing MSTR price patterns...")
        
        patterns = {}
        
        # Calculate returns
        returns = self.stock_data['Close'].pct_change().dropna()
        log_returns = np.log(self.stock_data['Close'] / self.stock_data['Close'].shift(1)).dropna()
        
        # Basic statistics
        patterns['return_stats'] = {
            'mean_return': returns.mean(),
            'volatility': returns.std() * np.sqrt(252),
            'skewness': returns.skew(),
            'kurtosis': returns.kurtosis(),
            'max_drawdown': self.calculate_max_drawdown(),
            'sharpe_ratio': self.calculate_sharpe_ratio(returns),
            'sortino_ratio': self.calculate_sortino_ratio(returns)
        }
        
        # Extreme movements (specific to MSTR's high volatility)
        extreme_threshold = returns.std() * 3
        extreme_up = returns[returns > extreme_threshold]
        extreme_down = returns[returns < -extreme_threshold]
        
        patterns['extreme_movements'] = {
            'extreme_up_days': len(extreme_up),
            'extreme_down_days': len(extreme_down),
            'extreme_up_frequency': len(extreme_up) / len(returns),
            'extreme_down_frequency': len(extreme_down) / len(returns),
            'avg_extreme_up': extreme_up.mean() if len(extreme_up) > 0 else 0,
            'avg_extreme_down': extreme_down.mean() if len(extreme_down) > 0 else 0
        }
        
        # Momentum patterns
        patterns['momentum_patterns'] = self.analyze_momentum_patterns(returns)
        
        # Volatility clustering
        patterns['volatility_clustering'] = self.analyze_volatility_clustering(returns)
        
        # Support and resistance levels
        patterns['support_resistance'] = self.find_support_resistance_levels()
        
        # Gap analysis (MSTR often gaps due to Bitcoin correlation)
        patterns['gap_analysis'] = self.analyze_price_gaps()
        
        self.pattern_metrics['price_patterns'] = patterns
        return patterns
    
    def analyze_volatility_regimes(self, n_regimes=3):
        """Identify volatility regimes using clustering"""
        print("Analyzing volatility regimes...")
        
        returns = self.stock_data['Close'].pct_change().dropna()
        
        # Calculate rolling volatility with different windows
        vol_features = pd.DataFrame()
        for window in [5, 10, 20, 30]:
            vol_features[f'vol_{window}'] = returns.rolling(window=window).std() * np.sqrt(252)
        
        # Remove NaN values
        vol_features = vol_features.dropna()
        
        # Standardize features
        scaler = StandardScaler()
        vol_features_scaled = scaler.fit_transform(vol_features)
        
        # Perform clustering
        kmeans = KMeans(n_clusters=n_regimes, random_state=42)
        regimes = kmeans.fit_predict(vol_features_scaled)
        
        # Create regime DataFrame
        regime_df = pd.DataFrame({
            'date': vol_features.index,
            'regime': regimes,
            'volatility': vol_features['vol_20']  # Use 20-day volatility as representative
        })
        
        # Analyze each regime
        regime_analysis = {}
        for regime in range(n_regimes):
            regime_data = regime_df[regime_df['regime'] == regime]
            regime_returns = returns.loc[regime_data['date']]
            
            regime_analysis[f'regime_{regime}'] = {
                'frequency': len(regime_data) / len(regime_df),
                'avg_volatility': regime_data['volatility'].mean(),
                'avg_return': regime_returns.mean(),
                'max_volatility': regime_data['volatility'].max(),
                'min_volatility': regime_data['volatility'].min(),
                'duration_days': len(regime_data)
            }
        
        self.volatility_regimes = {
            'regime_data': regime_df,
            'analysis': regime_analysis,
            'model': kmeans,
            'scaler': scaler
        }
        
        return regime_analysis
    
    def analyze_trend_patterns(self):
        """Analyze trend patterns and reversals"""
        print("Analyzing trend patterns...")
        
        price = self.stock_data['Close']
        returns = price.pct_change().dropna()
        
        trends = {}
        
        # Moving average trends
        for window in [20, 50, 100, 200]:
            ma = price.rolling(window=window).mean()
            trends[f'ma_{window}_trend'] = {
                'above_ma_frequency': (price > ma).sum() / len(price),
                'trend_strength': np.corrcoef(np.arange(len(ma.dropna())), ma.dropna())[0, 1]
            }
        
        # Trend persistence
        up_days = (returns > 0).astype(int)
        down_days = (returns < 0).astype(int)
        
        # Calculate streaks
        up_streaks = self.calculate_streaks(up_days)
        down_streaks = self.calculate_streaks(down_days)
        
        trends['streak_analysis'] = {
            'avg_up_streak': np.mean(up_streaks) if up_streaks else 0,
            'max_up_streak': max(up_streaks) if up_streaks else 0,
            'avg_down_streak': np.mean(down_streaks) if down_streaks else 0,
            'max_down_streak': max(down_streaks) if down_streaks else 0
        }
        
        # Trend reversal patterns
        trends['reversal_patterns'] = self.identify_reversal_patterns()
        
        # Seasonal patterns
        trends['seasonal_patterns'] = self.analyze_seasonal_patterns()
        
        self.trend_patterns = trends
        return trends
    
    def analyze_correlation_patterns(self, market_data=None):
        """Analyze correlation patterns with Bitcoin and market indices"""
        print("Analyzing correlation patterns...")
        
        correlations = {}
        
        # If market data is provided, analyze correlations
        if market_data is not None:
            mstr_returns = self.stock_data['Close'].pct_change().dropna()
            
            for col in market_data.columns:
                if 'Returns' in col or 'Close' in col:
                    market_returns = market_data[col].pct_change().dropna()
                    
                    # Align dates
                    common_dates = mstr_returns.index.intersection(market_returns.index)
                    if len(common_dates) > 30:  # Need sufficient data
                        mstr_aligned = mstr_returns.loc[common_dates]
                        market_aligned = market_returns.loc[common_dates]
                        
                        # Calculate rolling correlations
                        rolling_corr = mstr_aligned.rolling(window=30).corr(market_aligned)
                        
                        correlations[col] = {
                            'overall_correlation': mstr_aligned.corr(market_aligned),
                            'avg_rolling_correlation': rolling_corr.mean(),
                            'correlation_volatility': rolling_corr.std(),
                            'max_correlation': rolling_corr.max(),
                            'min_correlation': rolling_corr.min()
                        }
        
        # Bitcoin proxy analysis (using high volatility periods as proxy)
        returns = self.stock_data['Close'].pct_change().dropna()
        high_vol_periods = returns.rolling(window=20).std() > returns.rolling(window=20).std().quantile(0.8)
        
        correlations['bitcoin_proxy'] = {
            'high_volatility_frequency': high_vol_periods.sum() / len(high_vol_periods),
            'high_vol_return_mean': returns[high_vol_periods].mean(),
            'high_vol_return_std': returns[high_vol_periods].std()
        }
        
        self.correlation_patterns = correlations
        return correlations
    
    def analyze_options_patterns(self):
        """Analyze options-specific patterns"""
        if self.options_data is None:
            print("No options data available for pattern analysis")
            return {}
        
        print("Analyzing options patterns...")
        
        patterns = {}
        
        # Volatility smile analysis
        patterns['volatility_smile'] = self.analyze_volatility_smile()
        
        # Term structure analysis
        patterns['term_structure'] = self.analyze_term_structure()
        
        # Put-call ratio patterns
        patterns['put_call_ratio'] = self.analyze_put_call_ratio()
        
        # Moneyness patterns
        patterns['moneyness_patterns'] = self.analyze_moneyness_patterns()
        
        return patterns
    
    def calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        cumulative = (1 + self.stock_data['Close'].pct_change()).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        excess_returns = returns.mean() * 252 - risk_free_rate
        return excess_returns / (returns.std() * np.sqrt(252))
    
    def calculate_sortino_ratio(self, returns, risk_free_rate=0.02):
        """Calculate Sortino ratio"""
        excess_returns = returns.mean() * 252 - risk_free_rate
        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252)
        return excess_returns / downside_deviation if downside_deviation != 0 else 0
    
    def analyze_momentum_patterns(self, returns):
        """Analyze momentum patterns"""
        momentum = {}
        
        # Different momentum windows
        for window in [5, 10, 20]:
            momentum_series = returns.rolling(window=window).mean()
            
            momentum[f'momentum_{window}d'] = {
                'positive_momentum_freq': (momentum_series > 0).sum() / len(momentum_series.dropna()),
                'momentum_persistence': momentum_series.autocorr(lag=1),
                'momentum_volatility': momentum_series.std()
            }
        
        return momentum
    
    def analyze_volatility_clustering(self, returns):
        """Analyze volatility clustering (GARCH effects)"""
        vol_series = returns.rolling(window=20).std()
        
        clustering = {
            'volatility_autocorr_1': vol_series.autocorr(lag=1),
            'volatility_autocorr_5': vol_series.autocorr(lag=5),
            'volatility_persistence': vol_series.rolling(window=50).corr(vol_series.shift(1)).mean()
        }
        
        return clustering
    
    def find_support_resistance_levels(self, window=20):
        """Find support and resistance levels"""
        high_prices = self.stock_data['High']
        low_prices = self.stock_data['Low']
        
        # Find local maxima and minima
        resistance_indices, _ = find_peaks(high_prices, distance=window)
        support_indices, _ = find_peaks(-low_prices, distance=window)
        
        resistance_levels = high_prices.iloc[resistance_indices].values
        support_levels = low_prices.iloc[support_indices].values
        
        return {
            'resistance_levels': resistance_levels.tolist(),
            'support_levels': support_levels.tolist(),
            'current_resistance_distance': min(abs(self.stock_data['Close'].iloc[-1] - r) for r in resistance_levels) if len(resistance_levels) > 0 else None,
            'current_support_distance': min(abs(self.stock_data['Close'].iloc[-1] - s) for s in support_levels) if len(support_levels) > 0 else None
        }
    
    def analyze_price_gaps(self):
        """Analyze price gaps"""
        gaps = []
        
        for i in range(1, len(self.stock_data)):
            prev_close = self.stock_data['Close'].iloc[i-1]
            current_open = self.stock_data['Open'].iloc[i]
            
            gap_pct = (current_open - prev_close) / prev_close
            
            if abs(gap_pct) > 0.02:  # 2% threshold for significant gaps
                gaps.append({
                    'date': self.stock_data.index[i],
                    'gap_percent': gap_pct,
                    'gap_type': 'up' if gap_pct > 0 else 'down'
                })
        
        gap_df = pd.DataFrame(gaps)
        
        if len(gap_df) > 0:
            return {
                'total_gaps': len(gap_df),
                'up_gaps': len(gap_df[gap_df['gap_type'] == 'up']),
                'down_gaps': len(gap_df[gap_df['gap_type'] == 'down']),
                'avg_gap_size': gap_df['gap_percent'].abs().mean(),
                'max_gap_size': gap_df['gap_percent'].abs().max(),
                'gap_frequency': len(gap_df) / len(self.stock_data)
            }
        else:
            return {'total_gaps': 0}
    
    def calculate_streaks(self, binary_series):
        """Calculate consecutive streaks in binary series"""
        streaks = []
        current_streak = 0
        
        for value in binary_series:
            if value == 1:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        
        if current_streak > 0:
            streaks.append(current_streak)
        
        return streaks
    
    def identify_reversal_patterns(self):
        """Identify trend reversal patterns"""
        returns = self.stock_data['Close'].pct_change().dropna()
        
        # Simple reversal detection based on consecutive moves
        reversals = []
        
        for i in range(3, len(returns)):
            # Look for patterns like: down-down-up-up or up-up-down-down
            recent_moves = returns.iloc[i-3:i+1]
            
            if (recent_moves.iloc[0] < 0 and recent_moves.iloc[1] < 0 and 
                recent_moves.iloc[2] > 0 and recent_moves.iloc[3] > 0):
                reversals.append('bullish_reversal')
            elif (recent_moves.iloc[0] > 0 and recent_moves.iloc[1] > 0 and 
                  recent_moves.iloc[2] < 0 and recent_moves.iloc[3] < 0):
                reversals.append('bearish_reversal')
        
        return {
            'total_reversals': len(reversals),
            'bullish_reversals': reversals.count('bullish_reversal'),
            'bearish_reversals': reversals.count('bearish_reversal'),
            'reversal_frequency': len(reversals) / len(returns)
        }
    
    def analyze_seasonal_patterns(self):
        """Analyze seasonal patterns"""
        returns = self.stock_data['Close'].pct_change().dropna()
        
        # Add time features
        returns_df = pd.DataFrame({'returns': returns})
        returns_df['month'] = returns_df.index.month
        returns_df['day_of_week'] = returns_df.index.dayofweek
        returns_df['quarter'] = returns_df.index.quarter
        
        seasonal = {
            'monthly_patterns': returns_df.groupby('month')['returns'].agg(['mean', 'std']).to_dict(),
            'weekly_patterns': returns_df.groupby('day_of_week')['returns'].agg(['mean', 'std']).to_dict(),
            'quarterly_patterns': returns_df.groupby('quarter')['returns'].agg(['mean', 'std']).to_dict()
        }
        
        return seasonal
    
    def analyze_volatility_smile(self):
        """Analyze implied volatility smile"""
        if self.options_data is None:
            return {}
        
        # Group by expiration and analyze IV by moneyness
        smile_analysis = {}
        
        for exp_days in self.options_data['Expiration_Days'].unique():
            exp_data = self.options_data[self.options_data['Expiration_Days'] == exp_days]
            
            # Calculate implied volatility (using historical vol as proxy)
            smile_data = exp_data.groupby('Moneyness').agg({
                'Historical_Vol': 'mean',
                'Option_Price': 'mean'
            }).reset_index()
            
            smile_analysis[f'{exp_days}d'] = {
                'atm_vol': smile_data[smile_data['Moneyness'].between(0.95, 1.05)]['Historical_Vol'].mean(),
                'vol_skew': smile_data['Historical_Vol'].corr(smile_data['Moneyness']),
                'smile_curvature': self.calculate_smile_curvature(smile_data)
            }
        
        return smile_analysis
    
    def calculate_smile_curvature(self, smile_data):
        """Calculate volatility smile curvature"""
        if len(smile_data) < 3:
            return 0
        
        # Fit quadratic polynomial to vol vs moneyness
        try:
            coeffs = np.polyfit(smile_data['Moneyness'], smile_data['Historical_Vol'], 2)
            return coeffs[0]  # Quadratic coefficient indicates curvature
        except:
            return 0
    
    def analyze_term_structure(self):
        """Analyze volatility term structure"""
        if self.options_data is None:
            return {}
        
        term_structure = self.options_data.groupby('Expiration_Days').agg({
            'Historical_Vol': 'mean',
            'Option_Price': 'mean'
        }).reset_index()
        
        # Calculate term structure slope
        if len(term_structure) > 1:
            slope = np.corrcoef(term_structure['Expiration_Days'], term_structure['Historical_Vol'])[0, 1]
        else:
            slope = 0
        
        return {
            'term_structure_slope': slope,
            'short_term_vol': term_structure[term_structure['Expiration_Days'] <= 30]['Historical_Vol'].mean(),
            'long_term_vol': term_structure[term_structure['Expiration_Days'] > 60]['Historical_Vol'].mean()
        }
    
    def analyze_put_call_ratio(self):
        """Analyze put-call ratio patterns"""
        if self.options_data is None:
            return {}
        
        # Calculate put-call ratios by date
        daily_ratios = []
        
        for date in self.options_data['Date'].unique():
            day_data = self.options_data[self.options_data['Date'] == date]
            
            calls = day_data[day_data['Type'] == 'call']
            puts = day_data[day_data['Type'] == 'put']
            
            if len(calls) > 0 and len(puts) > 0:
                put_call_ratio = len(puts) / len(calls)
                daily_ratios.append({
                    'date': date,
                    'put_call_ratio': put_call_ratio
                })
        
        if daily_ratios:
            ratios_df = pd.DataFrame(daily_ratios)
            return {
                'avg_put_call_ratio': ratios_df['put_call_ratio'].mean(),
                'put_call_volatility': ratios_df['put_call_ratio'].std(),
                'max_put_call_ratio': ratios_df['put_call_ratio'].max(),
                'min_put_call_ratio': ratios_df['put_call_ratio'].min()
            }
        
        return {}
    
    def analyze_moneyness_patterns(self):
        """Analyze patterns by option moneyness"""
        if self.options_data is None:
            return {}
        
        # Define moneyness buckets
        self.options_data['moneyness_bucket'] = pd.cut(
            self.options_data['Moneyness'],
            bins=[0, 0.9, 0.95, 1.05, 1.1, 2.0],
            labels=['Deep OTM', 'OTM', 'ATM', 'ITM', 'Deep ITM']
        )
        
        patterns = {}
        
        for bucket in self.options_data['moneyness_bucket'].unique():
            if pd.isna(bucket):
                continue
                
            bucket_data = self.options_data[self.options_data['moneyness_bucket'] == bucket]
            
            patterns[bucket] = {
                'avg_price': bucket_data['Option_Price'].mean(),
                'price_volatility': bucket_data['Option_Price'].std(),
                'volume_share': len(bucket_data) / len(self.options_data),
                'avg_time_to_expiry': bucket_data['Time_to_Expiration'].mean()
            }
        
        return patterns
    
    def generate_pattern_report(self):
        """Generate comprehensive pattern analysis report"""
        print("\n" + "="*80)
        print("MSTR PATTERN ANALYSIS REPORT")
        print("="*80)
        
        # Run all analyses
        price_patterns = self.analyze_price_patterns()
        volatility_regimes = self.analyze_volatility_regimes()
        trend_patterns = self.analyze_trend_patterns()
        correlation_patterns = self.analyze_correlation_patterns()
        
        if self.options_data is not None:
            options_patterns = self.analyze_options_patterns()
        
        # Print key findings
        print(f"\n📈 PRICE PATTERN ANALYSIS:")
        print(f"   • Annual Volatility: {price_patterns['return_stats']['volatility']:.2%}")
        print(f"   • Sharpe Ratio: {price_patterns['return_stats']['sharpe_ratio']:.2f}")
        print(f"   • Max Drawdown: {price_patterns['return_stats']['max_drawdown']:.2%}")
        print(f"   • Extreme Movement Frequency: {price_patterns['extreme_movements']['extreme_up_frequency'] + price_patterns['extreme_movements']['extreme_down_frequency']:.2%}")
        
        print(f"\n🔄 VOLATILITY REGIMES:")
        for regime, data in volatility_regimes.items():
            print(f"   • {regime}: {data['frequency']:.1%} of time, {data['avg_volatility']:.1%} avg vol")
        
        print(f"\n📊 TREND PATTERNS:")
        streak_data = trend_patterns['streak_analysis']
        print(f"   • Average Up Streak: {streak_data['avg_up_streak']:.1f} days")
        print(f"   • Average Down Streak: {streak_data['avg_down_streak']:.1f} days")
        print(f"   • Max Up Streak: {streak_data['max_up_streak']} days")
        print(f"   • Max Down Streak: {streak_data['max_down_streak']} days")
        
        return {
            'price_patterns': price_patterns,
            'volatility_regimes': volatility_regimes,
            'trend_patterns': trend_patterns,
            'correlation_patterns': correlation_patterns
        }

if __name__ == "__main__":
    # Test pattern analysis
    from data_collector import MSTRDataCollector
    
    collector = MSTRDataCollector()
    stock_data = collector.fetch_stock_data()
    options_data = collector.generate_synthetic_options_data()
    
    analyzer = MSTRPatternAnalyzer(stock_data, options_data)
    report = analyzer.generate_pattern_report()
    
    print("Pattern analysis completed successfully!")
