"""
Training Pipeline for MSTR Derivatives Pricing Models
Handles multiple training iterations with different data splits and parameters
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from data_collector import MSTRDataCollector
from feature_engineering import FeatureEngineer
from ml_models import DerivativesPricingModels
import config

class TrainingPipeline:
    def __init__(self, n_iterations=5, random_state=42):
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.iteration_results = []
        self.best_models = {}
        self.convergence_metrics = {}
        
    def prepare_data(self, use_cached=True):
        """Prepare data for training"""
        print("Preparing data for training pipeline...")
        
        # Initialize data collector
        collector = MSTRDataCollector(
            ticker=config.TICKER,
            start_date=config.START_DATE,
            end_date=config.END_DATE
        )
        
        # Try to load cached data first
        if use_cached and collector.load_data():
            print("Using cached data...")
            stock_data = collector.stock_data
            options_data = collector.options_data
        else:
            print("Fetching fresh data...")
            # Fetch stock data
            stock_data = collector.fetch_stock_data()
            if stock_data is None:
                raise ValueError("Failed to fetch stock data")
            
            # Generate options data
            options_data = collector.generate_synthetic_options_data(
                risk_free_rate=config.RISK_FREE_RATE
            )
            if options_data is None:
                raise ValueError("Failed to generate options data")
            
            # Save data for future use
            collector.save_data()
        
        # Get market data
        market_data = collector.get_market_data()
        
        # Feature engineering
        engineer = FeatureEngineer()
        stock_features, options_features = engineer.engineer_features(
            stock_data, options_data, market_data
        )
        
        # Prepare ML features
        X, y = engineer.prepare_ml_features(options_features, 'Option_Price')
        
        return X, y, engineer, stock_features, options_features
    
    def create_time_based_splits(self, X, y, n_splits=5):
        """Create time-based splits for training"""
        # Ensure we have datetime index or create one
        if not isinstance(X.index, pd.DatetimeIndex):
            # If we don't have datetime index, create sequential splits
            tscv = TimeSeriesSplit(n_splits=n_splits)
            return list(tscv.split(X))
        
        # For datetime index, create manual time-based splits
        splits = []
        total_samples = len(X)
        
        for i in range(n_splits):
            # Each split uses progressively more data for training
            train_size = int(total_samples * (0.6 + i * 0.08))  # 60% to 92%
            test_size = int(total_samples * 0.2)  # Always 20% for testing
            
            if train_size + test_size > total_samples:
                train_size = total_samples - test_size
            
            train_indices = list(range(train_size))
            test_indices = list(range(train_size, min(train_size + test_size, total_samples)))
            
            splits.append((train_indices, test_indices))
        
        return splits
    
    def run_single_iteration(self, iteration, X, y, engineer, train_idx, test_idx):
        """Run a single training iteration"""
        print(f"\n{'='*50}")
        print(f"TRAINING ITERATION {iteration + 1}/{self.n_iterations}")
        print(f"{'='*50}")
        
        # Split data
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Further split training data for validation
        X_train_final, X_val, y_train_final, y_val = train_test_split(
            X_train, y_train, 
            test_size=config.VALIDATION_SIZE,
            random_state=self.random_state + iteration
        )
        
        # Scale features
        X_train_scaled, X_val_scaled = engineer.scale_features(X_train_final, X_val)
        X_test_scaled = pd.DataFrame(
            engineer.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        print(f"Training set: {X_train_scaled.shape}")
        print(f"Validation set: {X_val_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        
        # Initialize models for this iteration
        models = DerivativesPricingModels(random_state=self.random_state + iteration)
        
        # Train models with different parameters for each iteration
        iteration_params = self.get_iteration_parameters(iteration)
        
        # Neural Network
        nn_model, nn_history = models.train_neural_network(
            X_train_scaled.values, y_train_final.values,
            X_val_scaled.values, y_val.values,
            epochs=iteration_params['nn']['epochs'],
            batch_size=iteration_params['nn']['batch_size']
        )
        
        # Random Forest
        rf_model = models.train_random_forest(
            X_train_scaled, y_train_final,
            n_estimators=iteration_params['rf']['n_estimators'],
            max_depth=iteration_params['rf']['max_depth']
        )
        
        # XGBoost
        xgb_model = models.train_xgboost(
            X_train_scaled, y_train_final,
            X_val_scaled, y_val,
            n_estimators=iteration_params['xgb']['n_estimators'],
            learning_rate=iteration_params['xgb']['learning_rate']
        )
        
        # Evaluate models
        predictions = {}
        performance_metrics = {}
        
        for model_name, model in models.models.items():
            y_pred = models.evaluate_model(model_name, model, X_test_scaled, y_test)
            predictions[model_name] = y_pred
            performance_metrics[model_name] = models.model_performances[model_name].copy()
        
        # Ensemble prediction
        ensemble_pred, individual_preds = models.ensemble_predict(X_test_scaled)
        ensemble_rmse = np.sqrt(np.mean((y_test - ensemble_pred) ** 2))
        ensemble_r2 = 1 - np.sum((y_test - ensemble_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)
        
        performance_metrics['ensemble'] = {
            'RMSE': ensemble_rmse,
            'R2': ensemble_r2,
            'MSE': ensemble_rmse ** 2,
            'MAE': np.mean(np.abs(y_test - ensemble_pred)),
            'MAPE': np.mean(np.abs((y_test - ensemble_pred) / y_test)) * 100
        }
        
        print(f"\nEnsemble Performance:")
        print(f"RMSE: {ensemble_rmse:.6f}")
        print(f"R²: {ensemble_r2:.4f}")
        
        # Store iteration results
        iteration_result = {
            'iteration': iteration + 1,
            'train_size': len(X_train_scaled),
            'test_size': len(X_test_scaled),
            'parameters': iteration_params,
            'performance': performance_metrics,
            'predictions': predictions,
            'ensemble_prediction': ensemble_pred,
            'actual_values': y_test.values,
            'feature_importance': models.get_feature_importance_summary()
        }
        
        return iteration_result, models
    
    def get_iteration_parameters(self, iteration):
        """Get parameters for specific iteration"""
        # Vary parameters across iterations to test robustness
        base_params = {
            'nn': {
                'epochs': [80, 100, 120, 100, 90][iteration],
                'batch_size': [32, 64, 32, 48, 32][iteration]
            },
            'rf': {
                'n_estimators': [150, 200, 250, 200, 180][iteration],
                'max_depth': [12, 15, 18, 15, 14][iteration]
            },
            'xgb': {
                'n_estimators': [150, 200, 250, 200, 180][iteration],
                'learning_rate': [0.08, 0.1, 0.12, 0.1, 0.09][iteration]
            }
        }
        
        return base_params
    
    def analyze_convergence(self):
        """Analyze model convergence across iterations"""
        print("\nAnalyzing model convergence...")
        
        convergence_data = {
            'iteration': [],
            'model': [],
            'rmse': [],
            'r2': [],
            'mae': []
        }
        
        for result in self.iteration_results:
            iteration = result['iteration']
            for model_name, metrics in result['performance'].items():
                convergence_data['iteration'].append(iteration)
                convergence_data['model'].append(model_name)
                convergence_data['rmse'].append(metrics['RMSE'])
                convergence_data['r2'].append(metrics['R2'])
                convergence_data['mae'].append(metrics['MAE'])
        
        convergence_df = pd.DataFrame(convergence_data)
        
        # Calculate convergence metrics
        self.convergence_metrics = {}
        for model in convergence_df['model'].unique():
            model_data = convergence_df[convergence_df['model'] == model]
            
            self.convergence_metrics[model] = {
                'mean_rmse': model_data['rmse'].mean(),
                'std_rmse': model_data['rmse'].std(),
                'mean_r2': model_data['r2'].mean(),
                'std_r2': model_data['r2'].std(),
                'rmse_trend': np.polyfit(model_data['iteration'], model_data['rmse'], 1)[0],
                'r2_trend': np.polyfit(model_data['iteration'], model_data['r2'], 1)[0]
            }
        
        return convergence_df
    
    def identify_best_models(self):
        """Identify best performing models across iterations"""
        print("Identifying best models...")
        
        model_scores = {}
        
        for result in self.iteration_results:
            for model_name, metrics in result['performance'].items():
                if model_name not in model_scores:
                    model_scores[model_name] = []
                
                # Use composite score (weighted combination of metrics)
                composite_score = (
                    0.4 * (1 / (1 + metrics['RMSE'])) +  # Lower RMSE is better
                    0.3 * metrics['R2'] +                # Higher R2 is better
                    0.3 * (1 / (1 + metrics['MAPE']))    # Lower MAPE is better
                )
                model_scores[model_name].append(composite_score)
        
        # Calculate average scores
        for model_name in model_scores:
            avg_score = np.mean(model_scores[model_name])
            std_score = np.std(model_scores[model_name])
            
            self.best_models[model_name] = {
                'avg_score': avg_score,
                'std_score': std_score,
                'consistency': 1 / (1 + std_score),  # Higher is more consistent
                'scores': model_scores[model_name]
            }
        
        # Sort by average score
        sorted_models = sorted(
            self.best_models.items(),
            key=lambda x: x[1]['avg_score'],
            reverse=True
        )
        
        print("\nModel Rankings (by composite score):")
        for i, (model_name, metrics) in enumerate(sorted_models):
            print(f"{i+1}. {model_name.upper()}: "
                  f"Score={metrics['avg_score']:.4f} ± {metrics['std_score']:.4f}")
        
        return sorted_models
    
    def run_pipeline(self, use_cached_data=True):
        """Run the complete training pipeline"""
        print("Starting MSTR Derivatives Pricing Training Pipeline")
        print(f"Number of iterations: {self.n_iterations}")
        
        # Prepare data
        X, y, engineer, stock_features, options_features = self.prepare_data(use_cached_data)
        
        # Create time-based splits
        splits = self.create_time_based_splits(X, y, self.n_iterations)
        
        print(f"Data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Target range: {y.min():.4f} to {y.max():.4f}")
        
        # Run iterations
        all_models = []
        
        for i in tqdm(range(self.n_iterations), desc="Training Iterations"):
            train_idx, test_idx = splits[i]
            
            try:
                iteration_result, models = self.run_single_iteration(
                    i, X, y, engineer, train_idx, test_idx
                )
                
                self.iteration_results.append(iteration_result)
                all_models.append(models)
                
            except Exception as e:
                print(f"Error in iteration {i+1}: {e}")
                continue
        
        # Analyze results
        convergence_df = self.analyze_convergence()
        best_models = self.identify_best_models()
        
        # Save results
        self.save_results()
        
        return {
            'iteration_results': self.iteration_results,
            'convergence_metrics': self.convergence_metrics,
            'best_models': self.best_models,
            'convergence_data': convergence_df,
            'trained_models': all_models
        }
    
    def save_results(self):
        """Save training results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = f"results/training_pipeline_{timestamp}"
        os.makedirs(results_dir, exist_ok=True)
        
        # Save iteration results (without predictions to reduce size)
        simplified_results = []
        for result in self.iteration_results:
            simplified_result = result.copy()
            # Remove large arrays to save space
            simplified_result.pop('predictions', None)
            simplified_result.pop('ensemble_prediction', None)
            simplified_result.pop('actual_values', None)
            simplified_results.append(simplified_result)
        
        with open(f"{results_dir}/iteration_results.json", 'w') as f:
            json.dump(simplified_results, f, indent=2, default=str)
        
        # Save convergence metrics
        with open(f"{results_dir}/convergence_metrics.json", 'w') as f:
            json.dump(self.convergence_metrics, f, indent=2, default=str)
        
        # Save best models summary
        with open(f"{results_dir}/best_models.json", 'w') as f:
            json.dump(self.best_models, f, indent=2, default=str)
        
        print(f"Results saved to {results_dir}/")
        
        return results_dir
    
    def create_training_report(self):
        """Create a comprehensive training report"""
        if not self.iteration_results:
            print("No training results available")
            return
        
        print("\n" + "="*80)
        print("MSTR DERIVATIVES PRICING MODEL - TRAINING REPORT")
        print("="*80)
        
        print(f"\nTraining Configuration:")
        print(f"- Ticker: {config.TICKER}")
        print(f"- Training Iterations: {self.n_iterations}")
        print(f"- Date Range: {config.START_DATE} to {config.END_DATE}")
        print(f"- Total Samples: {len(self.iteration_results[0]['actual_values']) if self.iteration_results else 'N/A'}")
        
        print(f"\nModel Performance Summary:")
        for model_name, metrics in self.best_models.items():
            print(f"\n{model_name.upper()}:")
            print(f"  Average Score: {metrics['avg_score']:.4f} ± {metrics['std_score']:.4f}")
            print(f"  Consistency: {metrics['consistency']:.4f}")
        
        print(f"\nConvergence Analysis:")
        for model_name, metrics in self.convergence_metrics.items():
            print(f"\n{model_name.upper()}:")
            print(f"  Mean RMSE: {metrics['mean_rmse']:.6f} ± {metrics['std_rmse']:.6f}")
            print(f"  Mean R²: {metrics['mean_r2']:.4f} ± {metrics['std_r2']:.4f}")
            print(f"  RMSE Trend: {'Improving' if metrics['rmse_trend'] < 0 else 'Stable/Degrading'}")
            print(f"  R² Trend: {'Improving' if metrics['r2_trend'] > 0 else 'Stable/Degrading'}")

if __name__ == "__main__":
    # Run the training pipeline
    pipeline = TrainingPipeline(n_iterations=config.N_TRAINING_ITERATIONS)
    
    try:
        results = pipeline.run_pipeline(use_cached_data=True)
        pipeline.create_training_report()
        
        print("\nTraining pipeline completed successfully!")
        
    except Exception as e:
        print(f"Error running training pipeline: {e}")
        import traceback
        traceback.print_exc()
