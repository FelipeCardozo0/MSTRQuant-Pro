"""
Enhanced main application using service architecture and dependency injection
Phase 2: Architecture improvements implementation
"""

import sys
import os
import logging
from datetime import datetime
from typing import Dict, Any, Optional

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from architecture.service_registry import bootstrap_application, get_service
from architecture.interfaces import (
    IDataCollector, IFeatureEngineer, IModelTrainer, IDataValidator,
    IConfigurationService, ILogger, ICacheService, IMonitoringService, IErrorHandler
)

class MSTRDerivativesPricingSystemEnhanced:
    """Enhanced MSTR derivatives pricing system with service architecture"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # Bootstrap services
        self.registry = bootstrap_application(config)
        
        # Get core services
        self.logger = get_service(ILogger)
        self.config = get_service(IConfigurationService)
        self.cache = get_service(ICacheService)
        self.monitoring = get_service(IMonitoringService)
        self.error_handler = get_service(IErrorHandler)
        self.validator = get_service(IDataValidator)
        
        # Initialize data storage
        self.stock_data = None
        self.options_data = None
        self.features = None
        self.results = None
        
        self.logger.info("Enhanced MSTR Derivatives Pricing System initialized")
        self.monitoring.increment_counter("system.initialized")
    
    def collect_data(self, use_cached: bool = True) -> bool:
        """Step 1: Collect and prepare data with enhanced error handling"""
        self.logger.info("Starting data collection", step="1", use_cached=use_cached)
        start_time = datetime.now()
        
        try:
            # Check circuit breaker
            if self.error_handler.is_circuit_breaker_open("data_collector"):
                self.logger.error("Data collector circuit breaker is open")
                return False
            
            # Try cache first
            if use_cached:
                cached_data = self.cache.get("stock_data")
                if cached_data is not None:
                    self.stock_data = cached_data
                    self.logger.info("Using cached stock data")
                    self.monitoring.increment_counter("data.cache_hit")
                    return True
            
            # Get data collector service
            collector = get_service(IDataCollector)
            
            # Fetch data
            self.stock_data = collector.fetch_stock_data()
            self.options_data = collector.generate_realistic_options_data()
            
            # Validate data
            is_valid, errors = self.validator.validate_stock_data(self.stock_data)
            if not is_valid:
                self.logger.error("Stock data validation failed", errors=errors)
                self.error_handler.record_failure("data_collector")
                return False
            
            is_valid, errors = self.validator.validate_options_data(self.options_data)
            if not is_valid:
                self.logger.error("Options data validation failed", errors=errors)
                self.error_handler.record_failure("data_collector")
                return False
            
            # Cache the data
            self.cache.set("stock_data", self.stock_data, ttl=3600)  # 1 hour TTL
            self.cache.set("options_data", self.options_data, ttl=3600)
            
            # Record success
            self.error_handler.record_success("data_collector")
            
            # Record metrics
            duration = (datetime.now() - start_time).total_seconds() * 1000
            self.monitoring.record_timing("data.collection_duration_ms", duration)
            self.monitoring.increment_counter("data.collection_success")
            
            self.logger.info("Data collection completed successfully", 
                           stock_rows=len(self.stock_data), 
                           options_rows=len(self.options_data))
            
            return True
            
        except Exception as e:
            self.error_handler.handle_error(e, "data_collection")
            self.error_handler.record_failure("data_collector")
            self.monitoring.increment_counter("data.collection_failure")
            return False
    
    def engineer_features(self) -> bool:
        """Step 2: Engineer features with enhanced monitoring"""
        self.logger.info("Starting feature engineering", step="2")
        start_time = datetime.now()
        
        try:
            if self.stock_data is None or self.options_data is None:
                self.logger.error("No data available for feature engineering")
                return False
            
            # Check cache
            cache_key = f"features_{hash(str(self.stock_data.index))}"
            cached_features = self.cache.get(cache_key)
            if cached_features is not None:
                self.features = cached_features
                self.logger.info("Using cached features")
                self.monitoring.increment_counter("features.cache_hit")
                return True
            
            # Get feature engineer service
            engineer = get_service(IFeatureEngineer)
            
            # Create features
            stock_features = engineer.create_market_features(self.stock_data)
            options_features = engineer.create_options_features_secure(
                self.options_data, stock_features
            )
            
            # Validate features
            is_valid, errors = self.validator.validate_features(options_features)
            if not is_valid:
                self.logger.error("Feature validation failed", errors=errors)
                return False
            
            self.features = options_features
            
            # Cache features
            self.cache.set(cache_key, self.features, ttl=1800)  # 30 minutes TTL
            
            # Record metrics
            duration = (datetime.now() - start_time).total_seconds() * 1000
            self.monitoring.record_timing("features.engineering_duration_ms", duration)
            self.monitoring.record_metric("features.count", len(self.features.columns))
            self.monitoring.increment_counter("features.engineering_success")
            
            self.logger.info("Feature engineering completed", 
                           feature_count=len(self.features.columns),
                           sample_count=len(self.features))
            
            return True
            
        except Exception as e:
            self.error_handler.handle_error(e, "feature_engineering")
            self.monitoring.increment_counter("features.engineering_failure")
            return False
    
    def train_models(self, iterations: int = 5) -> bool:
        """Step 3: Train models with enhanced monitoring"""
        self.logger.info("Starting model training", step="3", iterations=iterations)
        start_time = datetime.now()
        
        try:
            if self.features is None:
                self.logger.error("No features available for training")
                return False
            
            # Get model trainer service
            trainer = get_service(IModelTrainer)
            
            # Prepare features
            engineer = get_service(IFeatureEngineer)
            X, y = engineer.prepare_ml_features_secure(self.features, 'Option_Price')
            
            # Record training metrics
            self.monitoring.record_metric("training.features_count", len(X.columns))
            self.monitoring.record_metric("training.samples_count", len(X))
            self.monitoring.record_metric("training.target_mean", float(y.mean()))
            self.monitoring.record_metric("training.target_std", float(y.std()))
            
            # Train models (simplified for demo)
            self.logger.info("Training Random Forest model...")
            rf_model = trainer.train_random_forest(X, y)
            
            # Evaluate model
            # Note: In a real implementation, you'd split the data properly
            y_pred = trainer.evaluate_model('random_forest', rf_model, X, y)
            
            # Calculate metrics manually since evaluate_model returns predictions
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            import numpy as np
            
            metrics = {
                'mse': mean_squared_error(y, y_pred),
                'mae': mean_absolute_error(y, y_pred),
                'rmse': np.sqrt(mean_squared_error(y, y_pred)),
                'r2': r2_score(y, y_pred),
                'mape': np.mean(np.abs((y - y_pred) / y)) * 100
            }
            
            # Record model performance
            for metric_name, value in metrics.items():
                self.monitoring.record_metric(f"model.{metric_name}", value)
            
            self.results = {
                'model': rf_model,
                'metrics': metrics,
                'features': X.columns.tolist()
            }
            
            # Record metrics
            duration = (datetime.now() - start_time).total_seconds() * 1000
            self.monitoring.record_timing("training.duration_ms", duration)
            self.monitoring.increment_counter("training.success")
            
            self.logger.info("Model training completed", metrics=metrics)
            
            return True
            
        except Exception as e:
            self.error_handler.handle_error(e, "model_training")
            self.monitoring.increment_counter("training.failure")
            return False
    
    def run_analysis(self, use_cached: bool = True, iterations: int = 5) -> Dict[str, Any]:
        """Run complete analysis with enhanced monitoring and error handling"""
        self.logger.info("Starting complete analysis", 
                        use_cached=use_cached, 
                        iterations=iterations)
        
        analysis_start = datetime.now()
        results = {
            'success': False,
            'steps_completed': [],
            'errors': [],
            'metrics': {},
            'timestamp': analysis_start.isoformat()
        }
        
        try:
            # Step 1: Data Collection
            if self.collect_data(use_cached):
                results['steps_completed'].append('data_collection')
            else:
                results['errors'].append('Data collection failed')
                return results
            
            # Step 2: Feature Engineering
            if self.engineer_features():
                results['steps_completed'].append('feature_engineering')
            else:
                results['errors'].append('Feature engineering failed')
                return results
            
            # Step 3: Model Training
            if self.train_models(iterations):
                results['steps_completed'].append('model_training')
            else:
                results['errors'].append('Model training failed')
                return results
            
            # Record overall success
            total_duration = (datetime.now() - analysis_start).total_seconds() * 1000
            self.monitoring.record_timing("analysis.total_duration_ms", total_duration)
            self.monitoring.increment_counter("analysis.success")
            
            results['success'] = True
            results['metrics'] = self.monitoring.get_metrics_summary()
            
            self.logger.info("Complete analysis finished successfully", 
                           duration_ms=total_duration,
                           steps=len(results['steps_completed']))
            
        except Exception as e:
            self.error_handler.handle_critical_error(e, "complete_analysis")
            results['errors'].append(str(e))
            self.monitoring.increment_counter("analysis.failure")
        
        return results
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health status"""
        return {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'services': self.registry.health_check(),
            'metrics': self.monitoring.get_metrics_summary(),
            'cache_stats': {
                'size': len(self.cache._cache) if hasattr(self.cache, '_cache') else 0
            }
        }

def main():
    """Main entry point for enhanced application"""
    print("🚀 MSTR DERIVATIVES PRICING SYSTEM - ENHANCED ARCHITECTURE")
    print("="*70)
    print("🏗️  Phase 2: Service Architecture & Dependency Injection")
    print("📅 Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("="*70)
    
    # Configuration
    config = {
        'ticker': 'MSTR',
        'start_date': '2023-01-01',
        'end_date': '2024-12-31',
        'iterations': 3
    }
    
    # Initialize system
    system = MSTRDerivativesPricingSystemEnhanced(config)
    
    try:
        # Run analysis
        results = system.run_analysis(use_cached=True, iterations=config['iterations'])
        
        if results['success']:
            print("\n🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
            print(f"✅ Steps completed: {', '.join(results['steps_completed'])}")
            print(f"📊 Metrics recorded: {len(results['metrics'])}")
            
            # Show system health
            health = system.get_system_health()
            print(f"\n🏥 System Health: {health['status']}")
            
        else:
            print("\n❌ ANALYSIS FAILED!")
            print(f"❌ Errors: {', '.join(results['errors'])}")
            print(f"✅ Partial steps: {', '.join(results['steps_completed'])}")
    
    except Exception as e:
        print(f"\n💥 CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Show final metrics
        print(f"\n📈 Final System Metrics:")
        health = system.get_system_health()
        metrics = health.get('metrics', {})
        
        for key, value in metrics.items():
            if isinstance(value, dict) and 'count' in value:
                print(f"   {key}: {value['count']} operations")
            elif isinstance(value, (int, float)):
                print(f"   {key}: {value}")

if __name__ == "__main__":
    main()
