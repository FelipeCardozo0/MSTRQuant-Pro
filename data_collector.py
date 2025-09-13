"""
Data Collection Module for MSTR Derivatives Pricing Model
Fetches stock data, calculates implied volatility, and prepares options data
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

class MSTRDataCollector:
    def __init__(self, ticker="MSTR", start_date="2020-01-01", end_date=None):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.stock_data = None
        self.options_data = None
        
    def fetch_stock_data(self):
        """Fetch historical stock data for MSTR"""
        print(f"Fetching stock data for {self.ticker}...")
        
        try:
            stock = yf.Ticker(self.ticker)
            self.stock_data = stock.history(start=self.start_date, end=self.end_date)
            
            # Check if data is empty and create synthetic data if needed
            if self.stock_data.empty or len(self.stock_data) == 0:
                print(f"No data returned from yfinance for {self.ticker}, generating synthetic data...")
                self.stock_data = self.generate_synthetic_stock_data()
            
            # Add basic calculations
            self.stock_data['Returns'] = self.stock_data['Close'].pct_change()
            self.stock_data['Log_Returns'] = np.log(self.stock_data['Close'] / self.stock_data['Close'].shift(1))
            self.stock_data['Volatility_10'] = self.stock_data['Returns'].rolling(window=10).std() * np.sqrt(252)
            self.stock_data['Volatility_20'] = self.stock_data['Returns'].rolling(window=20).std() * np.sqrt(252)
            self.stock_data['Volatility_30'] = self.stock_data['Returns'].rolling(window=30).std() * np.sqrt(252)
            
            print(f"Successfully prepared {len(self.stock_data)} days of stock data")
            return self.stock_data
            
        except Exception as e:
            print(f"Error fetching stock data: {e}")
            print("Generating synthetic data as fallback...")
            self.stock_data = self.generate_synthetic_stock_data()
            return self.stock_data
    
    def generate_synthetic_stock_data(self):
        """Generate synthetic stock data that mimics MSTR's characteristics"""
        print("Generating synthetic MSTR-like stock data...")
        
        # MSTR characteristics: high volatility, bitcoin correlation, momentum
        start_dt = pd.to_datetime(self.start_date)
        end_dt = pd.to_datetime(self.end_date)
        
        # Generate date range
        date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')
        # Filter to business days only
        business_days = date_range[date_range.dayofweek < 5]
        
        n_days = len(business_days)
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
        # MSTR-like parameters
        initial_price = 150.0  # Starting price
        annual_drift = 0.15    # 15% annual return expectation
        annual_vol = 0.85      # 85% annual volatility (very high like MSTR)
        
        # Generate returns with MSTR-like characteristics
        dt = 1/252  # Daily time step
        daily_drift = annual_drift * dt
        daily_vol = annual_vol * np.sqrt(dt)
        
        # Generate correlated random shocks (momentum effect)
        shocks = np.random.normal(0, 1, n_days)
        # Add momentum/correlation
        for i in range(1, len(shocks)):
            shocks[i] = 0.1 * shocks[i-1] + 0.9 * shocks[i]  # AR(1) process
        
        # Generate returns
        returns = daily_drift + daily_vol * shocks
        
        # Add some extreme events (MSTR often has big moves)
        extreme_event_prob = 0.02  # 2% chance per day
        for i in range(len(returns)):
            if np.random.random() < extreme_event_prob:
                # Random extreme move
                extreme_return = np.random.normal(0, 0.15)  # 15% std extreme move
                returns[i] += extreme_return
        
        # Generate price series
        prices = [initial_price]
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        # Generate OHLCV data
        stock_data = pd.DataFrame(index=business_days[:len(prices)])
        stock_data['Close'] = prices
        
        # Generate Open prices (small gap from previous close)
        stock_data['Open'] = stock_data['Close'].shift(1) * (1 + np.random.normal(0, 0.005, len(stock_data)))
        stock_data['Open'].iloc[0] = stock_data['Close'].iloc[0]
        
        # Generate High and Low
        daily_range = np.abs(np.random.normal(0.02, 0.01, len(stock_data)))  # 2% avg daily range
        stock_data['High'] = stock_data[['Open', 'Close']].max(axis=1) * (1 + daily_range/2)
        stock_data['Low'] = stock_data[['Open', 'Close']].min(axis=1) * (1 - daily_range/2)
        
        # Generate Volume (higher on big moves)
        base_volume = 1_000_000
        volume_multiplier = 1 + 2 * np.abs(returns)  # Higher volume on big moves
        stock_data['Volume'] = (base_volume * volume_multiplier).astype(int)
        
        print(f"Generated synthetic data: {len(stock_data)} days")
        print(f"Price range: ${stock_data['Close'].min():.2f} - ${stock_data['Close'].max():.2f}")
        print(f"Annualized volatility: {np.std(returns) * np.sqrt(252):.1%}")
        
        return stock_data
    
    def black_scholes_call(self, S, K, T, r, sigma):
        """Black-Scholes call option pricing formula"""
        if T <= 0:
            return max(S - K, 0)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call_price
    
    def black_scholes_put(self, S, K, T, r, sigma):
        """Black-Scholes put option pricing formula"""
        if T <= 0:
            return max(K - S, 0)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return put_price
    
    def calculate_implied_volatility(self, market_price, S, K, T, r, option_type='call'):
        """Calculate implied volatility using numerical methods"""
        def objective(sigma):
            if option_type == 'call':
                theoretical_price = self.black_scholes_call(S, K, T, r, sigma)
            else:
                theoretical_price = self.black_scholes_put(S, K, T, r, sigma)
            return abs(theoretical_price - market_price)
        
        try:
            result = minimize_scalar(objective, bounds=(0.01, 5.0), method='bounded')
            return result.x if result.success else np.nan
        except:
            return np.nan
    
    def _calculate_market_based_price(self, stock_price, strike, time_to_exp, option_type, 
                                    fear_level, liquidity, vol_env, daily_return):
        """Calculate option price based on market dynamics (not mathematical formulas)"""
        
        # Base price using market sentiment and supply/demand
        moneyness = stock_price / strike
        
        # Start with intrinsic value
        if option_type == 'call':
            intrinsic = max(stock_price - strike, 0)
        else:
            intrinsic = max(strike - stock_price, 0)
        
        # Market-driven time value (not formula-based)
        
        # 1. Fear/Greed impact
        if option_type == 'put':
            fear_premium = fear_level * stock_price * 0.1  # Puts more expensive when fearful
        else:
            fear_premium = (1 - fear_level) * stock_price * 0.05  # Calls cheaper when fearful
        
        # 2. Liquidity impact
        liquidity_penalty = (1 - liquidity) * stock_price * 0.15  # Illiquid = higher prices
        
        # 3. Volatility environment impact
        vol_premiums = {0: 0.02, 1: 0.08, 2: 0.20}  # Low/Med/High vol environments
        vol_premium = vol_premiums[vol_env] * stock_price
        
        # 4. Time decay (market-based, not mathematical)
        if time_to_exp < 0.08:  # < 30 days
            time_premium = stock_price * 0.05 * np.sqrt(time_to_exp)  # Gamma effect
        else:
            time_premium = stock_price * 0.03 * time_to_exp  # Linear decay
        
        # 5. Momentum effect
        momentum_factor = abs(daily_return) * stock_price * 0.1
        
        # 6. Supply/demand imbalance (random market forces)
        supply_demand = np.random.uniform(-0.1, 0.1) * stock_price
        
        # Combine all market factors
        market_time_value = (fear_premium + liquidity_penalty + vol_premium + 
                           time_premium + momentum_factor + supply_demand)
        
        total_price = intrinsic + max(market_time_value, 0.01)
        
        return total_price
    
    def _generate_market_chaos(self, moneyness, time_to_exp, option_type):
        """Generate chaotic market noise to break mathematical correlations"""
        
        # Multiple sources of chaotic noise
        
        # 1. Random market maker inventory effects
        inventory_noise = np.random.lognormal(0, 0.3)  # Log-normal for realistic skew
        
        # 2. Information asymmetry effects
        info_noise = np.random.uniform(0.7, 1.4)
        
        # 3. Behavioral trading biases
        if option_type == 'put' and moneyness < 0.95:  # OTM puts
            behavioral_bias = np.random.uniform(1.1, 1.8)  # Overpriced due to fear
        elif option_type == 'call' and moneyness > 1.05:  # OTM calls
            behavioral_bias = np.random.uniform(0.8, 1.2)  # Less consistent pricing
        else:
            behavioral_bias = np.random.uniform(0.9, 1.1)
        
        # 4. Time-dependent chaos (options closer to expiry more chaotic)
        if time_to_exp < 0.1:  # < 36 days
            time_chaos = np.random.uniform(0.5, 2.0)  # High chaos
        else:
            time_chaos = np.random.uniform(0.8, 1.2)  # Lower chaos
        
        # 5. Completely random market noise (the key chaos component)
        pure_chaos = np.random.lognormal(0, 0.4)
        
        # Combine all chaos factors
        total_chaos = inventory_noise * info_noise * behavioral_bias * time_chaos * pure_chaos
        
        # Bound the chaos to prevent extreme outliers
        return np.clip(total_chaos, 0.3, 3.0)
    
    def generate_realistic_options_data(self, risk_free_rate=0.05):
        """Generate realistic options data using market-based pricing (NOT Black-Scholes based)"""
        if self.stock_data is None:
            self.fetch_stock_data()
        
        print("Generating realistic market-based options data...")
        options_list = []
        
        # Create market environment variables
        np.random.seed(42)  # For reproducibility
        n_days = len(self.stock_data)
        
        # Market regime indicators (drive option pricing)
        market_fear = np.random.uniform(0.1, 0.9, n_days)  # Fear/greed index
        liquidity_stress = np.random.uniform(0.2, 1.0, n_days)  # Market liquidity
        vol_regime = np.random.choice([0, 1, 2], n_days, p=[0.6, 0.3, 0.1])  # 0=low, 1=med, 2=high vol
        
        # Generate options using market-based pricing (NOT formula-based)
        for i, (idx, row) in enumerate(self.stock_data.iterrows()):
            if pd.isna(row['Volatility_20']) or i >= len(market_fear):
                continue
                
            current_price = row['Close']
            daily_return = row.get('Returns', 0)
            
            # Market environment for this day
            fear_level = market_fear[i]
            liquidity = liquidity_stress[i]
            vol_env = vol_regime[i]
            
            # Generate strikes and expirations
            strike_multipliers = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
            expiration_days = [7, 14, 30, 60, 90]
            
            for strike_mult in strike_multipliers:
                for exp_days in expiration_days:
                    strike = current_price * strike_mult
                    time_to_exp = exp_days / 365.0
                    moneyness = current_price / strike
                    
                    # MARKET-BASED PRICING (not formula-based)
                    
                    # Base price using supply/demand dynamics
                    base_call_price = self._calculate_market_based_price(
                        current_price, strike, time_to_exp, 'call', 
                        fear_level, liquidity, vol_env, daily_return
                    )
                    
                    base_put_price = self._calculate_market_based_price(
                        current_price, strike, time_to_exp, 'put',
                        fear_level, liquidity, vol_env, daily_return
                    )
                    
                    # Add chaotic market noise (the key to breaking correlation)
                    chaos_factor_call = self._generate_market_chaos(moneyness, time_to_exp, 'call')
                    chaos_factor_put = self._generate_market_chaos(moneyness, time_to_exp, 'put')
                    
                    call_price = base_call_price * chaos_factor_call
                    put_price = base_put_price * chaos_factor_put
                    
                    # Ensure realistic bounds
                    call_intrinsic = max(current_price - strike, 0)
                    put_intrinsic = max(strike - current_price, 0)
                    call_price = max(call_price, call_intrinsic + 0.01)
                    put_price = max(put_price, put_intrinsic + 0.01)
                    
                    # Call option data
                    options_list.append({
                        'Date': idx,
                        'Type': 'call',
                        'Strike': strike,
                        'Expiration_Days': exp_days,
                        'Time_to_Expiration': time_to_exp,
                        'Stock_Price': current_price,
                        'Option_Price': call_price,
                        'Historical_Vol': row.get('Volatility_20', 0.5),
                        'Moneyness': current_price / strike,
                        'Risk_Free_Rate': risk_free_rate
                    })
                    
                    # Put option data
                    options_list.append({
                        'Date': idx,
                        'Type': 'put',
                        'Strike': strike,
                        'Expiration_Days': exp_days,
                        'Time_to_Expiration': time_to_exp,
                        'Stock_Price': current_price,
                        'Option_Price': put_price,
                        'Historical_Vol': row.get('Volatility_20', 0.5),
                        'Moneyness': current_price / strike,
                        'Risk_Free_Rate': risk_free_rate
                    })
        
        self.options_data = pd.DataFrame(options_list)
        print(f"Generated {len(self.options_data)} realistic options data points")
        return self.options_data
    
    # Keep backward compatibility
    def generate_synthetic_options_data(self, risk_free_rate=0.05):
        """Backward compatibility wrapper"""
        return self.generate_realistic_options_data(risk_free_rate)
    
    def get_market_data(self):
        """Get additional market data for feature engineering"""
        print("Fetching market data...")
        
        # Fetch VIX data for market volatility
        try:
            vix = yf.Ticker("^VIX")
            vix_data = vix.history(start=self.start_date, end=self.end_date)
            
            # Fetch SPY for market correlation
            spy = yf.Ticker("SPY")
            spy_data = spy.history(start=self.start_date, end=self.end_date)
            
            # Create market data DataFrame
            market_data = pd.DataFrame(index=self.stock_data.index)
            
            # Handle VIX data
            if not vix_data.empty:
                market_data['VIX'] = vix_data['Close'].reindex(self.stock_data.index, method='ffill')
            else:
                print("VIX data not available, generating synthetic VIX...")
                # Generate synthetic VIX data (typically 15-25 range)
                market_data['VIX'] = np.random.normal(20, 5, len(self.stock_data.index))
                market_data['VIX'] = np.clip(market_data['VIX'], 10, 50)
            
            # Handle SPY data
            if not spy_data.empty:
                market_data['SPY_Close'] = spy_data['Close'].reindex(self.stock_data.index, method='ffill')
                market_data['SPY_Returns'] = market_data['SPY_Close'].pct_change()
            else:
                print("SPY data not available, generating synthetic SPY...")
                # Generate synthetic SPY returns (lower volatility than MSTR)
                spy_returns = np.random.normal(0.0003, 0.01, len(self.stock_data.index))  # ~15% annual vol
                spy_prices = [400]  # Starting SPY price
                for ret in spy_returns[1:]:
                    spy_prices.append(spy_prices[-1] * (1 + ret))
                market_data['SPY_Close'] = spy_prices[:len(self.stock_data.index)]
                market_data['SPY_Returns'] = market_data['SPY_Close'].pct_change()
            
            print(f"Market data prepared: {market_data.shape[1]} indicators")
            return market_data
            
        except Exception as e:
            print(f"Error fetching market data: {e}")
            print("Generating synthetic market data...")
            # Generate synthetic market data
            market_data = pd.DataFrame(index=self.stock_data.index)
            market_data['VIX'] = np.random.normal(20, 5, len(self.stock_data.index))
            market_data['VIX'] = np.clip(market_data['VIX'], 10, 50)
            
            spy_returns = np.random.normal(0.0003, 0.01, len(self.stock_data.index))
            spy_prices = [400]
            for ret in spy_returns[1:]:
                spy_prices.append(spy_prices[-1] * (1 + ret))
            market_data['SPY_Close'] = spy_prices[:len(self.stock_data.index)]
            market_data['SPY_Returns'] = market_data['SPY_Close'].pct_change()
            
            return market_data
    
    def save_data(self, filename_prefix="mstr_data"):
        """Save collected data to CSV files"""
        if self.stock_data is not None:
            stock_file = f"{filename_prefix}_stock.csv"
            self.stock_data.to_csv(stock_file)
            print(f"Stock data saved to {stock_file}")
        
        if self.options_data is not None:
            options_file = f"{filename_prefix}_options.csv"
            self.options_data.to_csv(options_file, index=False)
            print(f"Options data saved to {options_file}")
    
    def load_data(self, filename_prefix="mstr_data"):
        """Load data from CSV files"""
        try:
            stock_file = f"{filename_prefix}_stock.csv"
            self.stock_data = pd.read_csv(stock_file, index_col=0, parse_dates=True)
            print(f"Stock data loaded from {stock_file}")
            
            options_file = f"{filename_prefix}_options.csv"
            self.options_data = pd.read_csv(options_file, parse_dates=['Date'])
            print(f"Options data loaded from {options_file}")
            
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False

if __name__ == "__main__":
    # Test the data collector
    collector = MSTRDataCollector()
    
    # Fetch stock data
    stock_data = collector.fetch_stock_data()
    print(f"Stock data shape: {stock_data.shape}")
    
    # Generate options data
    options_data = collector.generate_synthetic_options_data()
    print(f"Options data shape: {options_data.shape}")
    
    # Get market data
    market_data = collector.get_market_data()
    print(f"Market data shape: {market_data.shape}")
    
    # Save data
    collector.save_data()
    
    print("Data collection completed successfully!")
