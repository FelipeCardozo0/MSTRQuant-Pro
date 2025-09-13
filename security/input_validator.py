"""
Input validation framework for MSTR derivatives pricing system
"""

import re
from typing import Dict, Any, Tuple
from decimal import Decimal, InvalidOperation

class ValidationError(Exception):
    """Custom exception for validation errors"""
    pass

class MSTRInputValidator:
    """Comprehensive input validator for financial parameters"""
    
    # Define business rules
    MIN_STOCK_PRICE = Decimal('0.01')
    MAX_STOCK_PRICE = Decimal('10000.00')
    MIN_STRIKE = Decimal('0.01')
    MAX_STRIKE = Decimal('10000.00')
    MIN_DAYS_TO_EXP = 0
    MAX_DAYS_TO_EXP = 365
    MIN_VOLATILITY = Decimal('0.001')
    MAX_VOLATILITY = Decimal('5.0')
    
    @classmethod
    def validate_option_params(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate option pricing parameters"""
        try:
            # Validate stock price
            stock_price = cls._validate_decimal(
                params.get('stock_price'), 
                cls.MIN_STOCK_PRICE, 
                cls.MAX_STOCK_PRICE,
                'stock_price'
            )
            
            # Validate strike
            strike = cls._validate_decimal(
                params.get('strike'),
                cls.MIN_STRIKE,
                cls.MAX_STRIKE,
                'strike'
            )
            
            # Validate days to expiration
            days_to_exp = cls._validate_integer(
                params.get('days_to_expiration'),
                cls.MIN_DAYS_TO_EXP,
                cls.MAX_DAYS_TO_EXP,
                'days_to_expiration'
            )
            
            # Validate volatility
            volatility = cls._validate_decimal(
                params.get('volatility'),
                cls.MIN_VOLATILITY,
                cls.MAX_VOLATILITY,
                'volatility'
            )
            
            # Validate option type
            option_type = cls._validate_option_type(params.get('option_type'))
            
            # Validate risk-free rate (optional)
            risk_free_rate = cls._validate_decimal(
                params.get('risk_free_rate', 0.05),
                Decimal('0.0'),
                Decimal('1.0'),
                'risk_free_rate'
            )
            
            return {
                'stock_price': float(stock_price),
                'strike': float(strike),
                'days_to_expiration': days_to_exp,
                'volatility': float(volatility),
                'option_type': option_type,
                'risk_free_rate': float(risk_free_rate)
            }
            
        except Exception as e:
            raise ValidationError(f"Parameter validation failed: {str(e)}")
    
    @classmethod
    def _validate_decimal(cls, value: Any, min_val: Decimal, max_val: Decimal, field_name: str) -> Decimal:
        """Validate decimal values with bounds checking"""
        if value is None:
            raise ValidationError(f"{field_name} is required")
        
        try:
            decimal_val = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError):
            raise ValidationError(f"{field_name} must be a valid number")
        
        if decimal_val < min_val or decimal_val > max_val:
            raise ValidationError(f"{field_name} must be between {min_val} and {max_val}")
        
        return decimal_val
    
    @classmethod
    def _validate_integer(cls, value: Any, min_val: int, max_val: int, field_name: str) -> int:
        """Validate integer values with bounds checking"""
        if value is None:
            raise ValidationError(f"{field_name} is required")
        
        try:
            int_val = int(value)
        except (ValueError, TypeError):
            raise ValidationError(f"{field_name} must be a valid integer")
        
        if int_val < min_val or int_val > max_val:
            raise ValidationError(f"{field_name} must be between {min_val} and {max_val}")
        
        return int_val
    
    @classmethod
    def _validate_option_type(cls, value: Any) -> str:
        """Validate option type"""
        if value is None:
            raise ValidationError("option_type is required")
        
        option_type = str(value).lower().strip()
        if option_type not in ['call', 'put']:
            raise ValidationError("option_type must be 'call' or 'put'")
        
        return option_type
    
    @classmethod
    def validate_batch_params(cls, options_list: list) -> list:
        """Validate batch option parameters"""
        if not isinstance(options_list, list):
            raise ValidationError("options must be a list")
        
        if len(options_list) > 1000:  # Limit batch size
            raise ValidationError("Batch size cannot exceed 1000 options")
        
        validated_options = []
        for i, option_params in enumerate(options_list):
            try:
                validated_params = cls.validate_option_params(option_params)
                validated_options.append(validated_params)
            except ValidationError as e:
                raise ValidationError(f"Option {i}: {str(e)}")
        
        return validated_options
