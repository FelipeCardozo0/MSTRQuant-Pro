"""
Machine Learning Models for MSTR Derivatives Pricing
Implements Neural Network, Random Forest, and XGBoost models
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import warnings
warnings.filterwarnings('ignore')

class DerivativesPricingModels:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.model_performances = {}
        self.feature_importances = {}
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
    
    def create_neural_network(self, input_dim, hidden_layers=[128, 64, 32], 
                            dropout_rate=0.3, learning_rate=0.001):
        """Create a deep neural network for options pricing"""
        model = Sequential()
        
        # Input layer
        model.add(Dense(hidden_layers[0], input_dim=input_dim, activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
        
        # Hidden layers
        for units in hidden_layers[1:]:
            model.add(Dense(units, activation='relu'))
            model.add(BatchNormalization())
            model.add(Dropout(dropout_rate))
        
        # Output layer
        model.add(Dense(1, activation='linear'))
        
        # Compile model
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def train_neural_network(self, X_train, y_train, X_val, y_val, 
                           epochs=100, batch_size=32, early_stopping_patience=15):
        """Train neural network model"""
        print("Training Neural Network...")
        
        # Create model
        model = self.create_neural_network(
            input_dim=X_train.shape[1],
            hidden_layers=[128, 64, 32],
            dropout_rate=0.3,
            learning_rate=0.001
        )
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        self.models['neural_network'] = model
        return model, history
    
    def train_random_forest(self, X_train, y_train, n_estimators=200, 
                          max_depth=15, min_samples_split=5, min_samples_leaf=2):
        """Train Random Forest model"""
        print("Training Random Forest...")
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Store feature importances
        if hasattr(X_train, 'columns'):
            self.feature_importances['random_forest'] = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        self.models['random_forest'] = model
        return model
    
    def train_xgboost(self, X_train, y_train, X_val, y_val, 
                     n_estimators=200, max_depth=8, learning_rate=0.1,
                     subsample=0.8, colsample_bytree=0.8):
        """Train XGBoost model"""
        print("Training XGBoost...")
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        # Train with early stopping
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=20,
            verbose=False
        )
        
        # Store feature importances
        if hasattr(X_train, 'columns'):
            self.feature_importances['xgboost'] = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        self.models['xgboost'] = model
        return model
    
    def hyperparameter_tuning(self, model_type, X_train, y_train, cv=5):
        """Perform hyperparameter tuning for specified model"""
        print(f"Performing hyperparameter tuning for {model_type}...")
        
        if model_type == 'random_forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestRegressor(random_state=self.random_state)
            
        elif model_type == 'xgboost':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [6, 8, 10],
                'learning_rate': [0.05, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0]
            }
            base_model = xgb.XGBRegressor(random_state=self.random_state)
            
        else:
            print(f"Hyperparameter tuning not implemented for {model_type}")
            return None
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters for {model_type}: {grid_search.best_params_}")
        print(f"Best CV score: {-grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def evaluate_model(self, model_name, model, X_test, y_test):
        """Evaluate model performance"""
        if model_name == 'neural_network':
            y_pred = model.predict(X_test).flatten()
        else:
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Calculate percentage errors
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        # Store performance metrics
        self.model_performances[model_name] = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
        
        print(f"\n{model_name.upper()} Performance:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"R²: {r2:.4f}")
        print(f"MAPE: {mape:.2f}%")
        
        return y_pred
    
    def cross_validate_models(self, X, y, cv=5):
        """Perform cross-validation for all models"""
        print("Performing cross-validation...")
        
        cv_results = {}
        
        # Random Forest CV
        if 'random_forest' in self.models:
            rf_scores = cross_val_score(
                self.models['random_forest'], X, y,
                cv=cv, scoring='neg_mean_squared_error'
            )
            cv_results['random_forest'] = {
                'mean_score': -rf_scores.mean(),
                'std_score': rf_scores.std(),
                'scores': -rf_scores
            }
        
        # XGBoost CV
        if 'xgboost' in self.models:
            xgb_scores = cross_val_score(
                self.models['xgboost'], X, y,
                cv=cv, scoring='neg_mean_squared_error'
            )
            cv_results['xgboost'] = {
                'mean_score': -xgb_scores.mean(),
                'std_score': xgb_scores.std(),
                'scores': -xgb_scores
            }
        
        return cv_results
    
    def ensemble_predict(self, X, weights=None):
        """Create ensemble predictions from all trained models with proper error handling"""
        if not self.models:
            raise ValueError("No models have been trained yet")
        
        predictions = {}
        valid_predictions = {}
        
        # Get predictions from all models with error handling
        for model_name, model in self.models.items():
            try:
                if model_name == 'neural_network':
                    pred = model.predict(X, verbose=0).flatten()
                else:
                    pred = model.predict(X)
                
                # Check for NaN or infinite values
                if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
                    print(f"Warning: {model_name} produced NaN/Inf predictions, skipping from ensemble")
                    continue
                    
                predictions[model_name] = pred
                valid_predictions[model_name] = pred
                
            except Exception as e:
                print(f"Error getting predictions from {model_name}: {e}")
                continue
        
        if not valid_predictions:
            raise ValueError("No valid model predictions available for ensemble")
        
        # Convert to DataFrame for easier manipulation
        pred_df = pd.DataFrame(predictions)
        
        # Use equal weights if none provided, only for valid models
        if weights is None:
            weights = {name: 1.0 for name in valid_predictions.keys()}
        else:
            # Filter weights to only include valid models
            weights = {name: weight for name, weight in weights.items() 
                      if name in valid_predictions}
        
        if not weights:
            raise ValueError("No valid weights for ensemble")
        
        # Weighted average with proper normalization
        ensemble_pred = np.zeros(len(X))
        total_weight = sum(weights.values())
        
        for model_name, weight in weights.items():
            if model_name in valid_predictions:
                contribution = (weight / total_weight) * valid_predictions[model_name]
                ensemble_pred += contribution
        
        # Final validation
        if np.any(np.isnan(ensemble_pred)) or np.any(np.isinf(ensemble_pred)):
            print("Warning: Ensemble produced NaN/Inf predictions")
            # Return simple average as fallback
            ensemble_pred = np.mean(list(valid_predictions.values()), axis=0)
        
        return ensemble_pred, pred_df
    
    def save_models(self, model_dir="models"):
        """Save all trained models"""
        import os
        os.makedirs(model_dir, exist_ok=True)
        
        for model_name, model in self.models.items():
            if model_name == 'neural_network':
                model.save(f"{model_dir}/{model_name}.h5")
            else:
                joblib.dump(model, f"{model_dir}/{model_name}.pkl")
        
        # Save feature importances
        for model_name, importance_df in self.feature_importances.items():
            importance_df.to_csv(f"{model_dir}/{model_name}_feature_importance.csv", index=False)
        
        # Save performance metrics
        performance_df = pd.DataFrame(self.model_performances).T
        performance_df.to_csv(f"{model_dir}/model_performances.csv")
        
        print(f"Models saved to {model_dir}/")
    
    def load_models(self, model_dir="models"):
        """Load saved models"""
        import os
        from tensorflow.keras.models import load_model
        
        # Load neural network
        nn_path = f"{model_dir}/neural_network.h5"
        if os.path.exists(nn_path):
            self.models['neural_network'] = load_model(nn_path)
        
        # Load other models
        for model_name in ['random_forest', 'xgboost']:
            model_path = f"{model_dir}/{model_name}.pkl"
            if os.path.exists(model_path):
                self.models[model_name] = joblib.load(model_path)
        
        # Load performance metrics
        perf_path = f"{model_dir}/model_performances.csv"
        if os.path.exists(perf_path):
            perf_df = pd.read_csv(perf_path, index_col=0)
            self.model_performances = perf_df.to_dict('index')
        
        print(f"Models loaded from {model_dir}/")
    
    def get_feature_importance_summary(self):
        """Get summary of feature importances across models"""
        if not self.feature_importances:
            print("No feature importances available")
            return None
        
        # Combine feature importances from all models
        combined_importance = pd.DataFrame()
        
        for model_name, importance_df in self.feature_importances.items():
            temp_df = importance_df.copy()
            temp_df.columns = ['feature', f'{model_name}_importance']
            
            if combined_importance.empty:
                combined_importance = temp_df
            else:
                combined_importance = combined_importance.merge(
                    temp_df, on='feature', how='outer'
                )
        
        # Calculate average importance
        importance_cols = [col for col in combined_importance.columns if 'importance' in col]
        combined_importance['avg_importance'] = combined_importance[importance_cols].mean(axis=1)
        combined_importance = combined_importance.sort_values('avg_importance', ascending=False)
        
        return combined_importance

if __name__ == "__main__":
    # Test the models
    print("Testing ML Models...")
    
    # Generate sample data for testing
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + 0.1 * np.random.randn(n_samples)  # Simple linear relationship
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Initialize models
    models = DerivativesPricingModels()
    
    # Train models
    models.train_neural_network(X_train, y_train, X_val, y_val, epochs=50)
    models.train_random_forest(X_train, y_train)
    models.train_xgboost(X_train, y_train, X_val, y_val)
    
    # Evaluate models
    for model_name, model in models.models.items():
        models.evaluate_model(model_name, model, X_test, y_test)
    
    # Test ensemble
    ensemble_pred, individual_preds = models.ensemble_predict(X_test)
    print(f"\nEnsemble RMSE: {np.sqrt(mean_squared_error(y_test, ensemble_pred)):.6f}")
    
    print("ML Models testing completed successfully!")
