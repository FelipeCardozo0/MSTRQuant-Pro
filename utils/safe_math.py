"""
Safe mathematical operations for financial calculations
"""

import numpy as np
import pandas as pd
from typing import Union, Optional
import warnings

class SafeMath:
    """Safe mathematical operations with proper error handling"""
    
    EPSILON = 1e-10  # Small value for floating point comparisons
    
    @staticmethod
    def safe_divide(numerator: Union[float, int, np.ndarray, pd.Series], 
                   denominator: Union[float, int, np.ndarray, pd.Series], 
                   default: float = 0.0) -> Union[float, np.ndarray, pd.Series]:
        """Safe division with zero protection"""
        # Handle pandas Series
        if isinstance(denominator, pd.Series):
            result = pd.Series(index=denominator.index, dtype=float)
            for i in range(len(denominator)):
                if abs(denominator.iloc[i]) < SafeMath.EPSILON:
                    result.iloc[i] = default
                else:
                    result.iloc[i] = numerator.iloc[i] / denominator.iloc[i]
            return result
        
        # Handle numpy arrays
        if isinstance(denominator, np.ndarray):
            result = np.where(np.abs(denominator) < SafeMath.EPSILON, default, numerator / denominator)
            return result
        
        # Handle scalar values
        if abs(denominator) < SafeMath.EPSILON:
            warnings.warn(f"Division by near-zero value: {denominator}")
            return default
        return numerator / denominator
    
    @staticmethod
    def safe_sqrt(value: Union[float, int]) -> float:
        """Safe square root with negative value protection"""
        if value < 0:
            warnings.warn(f"Square root of negative value: {value}")
            return 0.0
        return np.sqrt(value)
    
    @staticmethod
    def safe_log(value: Union[float, int]) -> float:
        """Safe logarithm with zero/negative protection"""
        if value <= 0:
            warnings.warn(f"Logarithm of non-positive value: {value}")
            return 0.0
        return np.log(value)
    
    @staticmethod
    def safe_exp(value: Union[float, int]) -> float:
        """Safe exponential with overflow protection"""
        if value > 700:  # Prevent overflow
            warnings.warn(f"Exponential overflow protection: {value}")
            return np.exp(700)
        return np.exp(value)
    
    @staticmethod
    def is_near_zero(value: Union[float, int]) -> bool:
        """Check if value is near zero"""
        return abs(value) < SafeMath.EPSILON
    
    @staticmethod
    def is_valid_financial_value(value: Union[float, int]) -> bool:
        """Check if value is valid for financial calculations"""
        return (not np.isnan(value) and 
                not np.isinf(value) and 
                value >= 0)
    
    @staticmethod
    def safe_percentage_change(current: float, previous: float) -> float:
        """Calculate safe percentage change"""
        if SafeMath.is_near_zero(previous):
            return 0.0
        return (current - previous) / abs(previous)
    
    @staticmethod
    def safe_volatility(returns: np.ndarray, window: int = 252) -> float:
        """Calculate safe annualized volatility"""
        if len(returns) < 2:
            return 0.0
        
        std_dev = np.std(returns, ddof=1)
        if np.isnan(std_dev) or np.isinf(std_dev):
            return 0.0
        
        return std_dev * SafeMath.safe_sqrt(window)
