"""
Visualization Module for MSTR Derivatives Pricing Model
Creates comprehensive charts and reports for model analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class MSTRVisualizer:
    def __init__(self, figsize=(12, 8)):
        self.figsize = figsize
        self.color_palette = sns.color_palette("husl", 10)
        
    def plot_stock_analysis(self, stock_data, save_path=None):
        """Create comprehensive stock analysis plots"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('MSTR Stock Analysis', fontsize=16, fontweight='bold')
        
        # Price and volume
        ax1 = axes[0, 0]
        ax1_twin = ax1.twinx()
        
        ax1.plot(stock_data.index, stock_data['Close'], color='blue', linewidth=2, label='Close Price')
        ax1.plot(stock_data.index, stock_data['Close'].rolling(20).mean(), color='red', alpha=0.7, label='20-day MA')
        ax1.plot(stock_data.index, stock_data['Close'].rolling(50).mean(), color='green', alpha=0.7, label='50-day MA')
        ax1.set_title('Price Movement with Moving Averages')
        ax1.set_ylabel('Price ($)')
        ax1.legend(loc='upper left')
        
        ax1_twin.bar(stock_data.index, stock_data['Volume'], alpha=0.3, color='gray', label='Volume')
        ax1_twin.set_ylabel('Volume')
        ax1_twin.legend(loc='upper right')
        
        # Returns distribution
        ax2 = axes[0, 1]
        returns = stock_data['Close'].pct_change().dropna()
        ax2.hist(returns, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
        ax2.set_title('Daily Returns Distribution')
        ax2.set_xlabel('Daily Returns')
        ax2.set_ylabel('Frequency')
        ax2.legend()
        
        # Volatility over time
        ax3 = axes[1, 0]
        volatility = returns.rolling(window=20).std() * np.sqrt(252)
        ax3.plot(volatility.index, volatility, color='orange', linewidth=2)
        ax3.fill_between(volatility.index, volatility, alpha=0.3, color='orange')
        ax3.set_title('20-Day Rolling Volatility')
        ax3.set_ylabel('Annualized Volatility')
        ax3.set_xlabel('Date')
        
        # Drawdown
        ax4 = axes[1, 1]
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        ax4.fill_between(drawdown.index, drawdown, 0, alpha=0.5, color='red')
        ax4.plot(drawdown.index, drawdown, color='darkred', linewidth=1)
        ax4.set_title('Drawdown Analysis')
        ax4.set_ylabel('Drawdown (%)')
        ax4.set_xlabel('Date')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/stock_analysis.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_model_performance(self, iteration_results, save_path=None):
        """Plot model performance across iterations"""
        # Prepare data
        performance_data = []
        for result in iteration_results:
            for model_name, metrics in result['performance'].items():
                performance_data.append({
                    'iteration': result['iteration'],
                    'model': model_name,
                    'rmse': metrics['RMSE'],
                    'r2': metrics['R2'],
                    'mae': metrics['MAE'],
                    'mape': metrics['MAPE']
                })
        
        df = pd.DataFrame(performance_data)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Model Performance Across Iterations', fontsize=16, fontweight='bold')
        
        # RMSE
        ax1 = axes[0, 0]
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            ax1.plot(model_data['iteration'], model_data['rmse'], 
                    marker='o', linewidth=2, label=model.upper())
        ax1.set_title('RMSE Across Iterations')
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('RMSE')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # R²
        ax2 = axes[0, 1]
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            ax2.plot(model_data['iteration'], model_data['r2'], 
                    marker='s', linewidth=2, label=model.upper())
        ax2.set_title('R² Score Across Iterations')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('R² Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # MAE
        ax3 = axes[1, 0]
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            ax3.plot(model_data['iteration'], model_data['mae'], 
                    marker='^', linewidth=2, label=model.upper())
        ax3.set_title('MAE Across Iterations')
        ax3.set_xlabel('Iteration')
        ax3.set_ylabel('MAE')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # MAPE
        ax4 = axes[1, 1]
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            ax4.plot(model_data['iteration'], model_data['mape'], 
                    marker='D', linewidth=2, label=model.upper())
        ax4.set_title('MAPE Across Iterations')
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('MAPE (%)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/model_performance.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(self, feature_importance_dict, save_path=None):
        """Plot feature importance for different models"""
        n_models = len(feature_importance_dict)
        
        if n_models == 0:
            print("No feature importance data available")
            return
        
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
        if n_models == 1:
            axes = [axes]
        
        fig.suptitle('Feature Importance Across Models', fontsize=16, fontweight='bold')
        
        for i, (model_name, importance_df) in enumerate(feature_importance_dict.items()):
            ax = axes[i]
            
            # Take top 15 features
            top_features = importance_df.head(15)
            
            bars = ax.barh(range(len(top_features)), top_features['importance'])
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'], fontsize=10)
            ax.set_xlabel('Importance')
            ax.set_title(f'{model_name.upper()}\nTop Features')
            ax.grid(True, alpha=0.3, axis='x')
            
            # Color bars
            for j, bar in enumerate(bars):
                bar.set_color(self.color_palette[j % len(self.color_palette)])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/feature_importance.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_volatility_regimes(self, regime_data, stock_data, save_path=None):
        """Plot volatility regimes"""
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        fig.suptitle('MSTR Volatility Regime Analysis', fontsize=16, fontweight='bold')
        
        # Price with regime overlay
        ax1 = axes[0]
        
        # Plot price
        ax1.plot(stock_data.index, stock_data['Close'], color='black', linewidth=1, alpha=0.7, label='Price')
        
        # Color code by regime
        regime_colors = ['red', 'yellow', 'green']
        regime_names = ['High Vol', 'Medium Vol', 'Low Vol']
        
        for regime in range(3):
            regime_dates = regime_data[regime_data['regime'] == regime]['date']
            regime_prices = stock_data.loc[regime_dates, 'Close']
            
            ax1.scatter(regime_dates, regime_prices, 
                       c=regime_colors[regime], alpha=0.6, s=20, 
                       label=f'{regime_names[regime]} Regime')
        
        ax1.set_title('Stock Price with Volatility Regimes')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Volatility over time with regimes
        ax2 = axes[1]
        
        returns = stock_data['Close'].pct_change().dropna()
        volatility = returns.rolling(window=20).std() * np.sqrt(252)
        
        ax2.plot(volatility.index, volatility, color='blue', linewidth=2, alpha=0.7, label='20-day Volatility')
        
        # Add regime boundaries
        for regime in range(3):
            regime_dates = regime_data[regime_data['regime'] == regime]['date']
            regime_vol = volatility.loc[regime_dates]
            
            ax2.scatter(regime_dates, regime_vol, 
                       c=regime_colors[regime], alpha=0.8, s=30,
                       label=f'{regime_names[regime]} Regime')
        
        ax2.set_title('Volatility with Regime Classification')
        ax2.set_ylabel('Annualized Volatility')
        ax2.set_xlabel('Date')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/volatility_regimes.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_options_analysis(self, options_data, save_path=None):
        """Plot options-specific analysis"""
        if options_data is None:
            print("No options data available for visualization")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('MSTR Options Analysis', fontsize=16, fontweight='bold')
        
        # Volatility surface (simplified)
        ax1 = axes[0, 0]
        
        # Group by expiration and moneyness
        surface_data = options_data.groupby(['Expiration_Days', 'Moneyness'])['Historical_Vol'].mean().unstack()
        
        if not surface_data.empty:
            im = ax1.imshow(surface_data.values, cmap='viridis', aspect='auto')
            ax1.set_title('Implied Volatility Surface')
            ax1.set_xlabel('Moneyness Buckets')
            ax1.set_ylabel('Expiration Days')
            plt.colorbar(im, ax=ax1, label='Implied Volatility')
        
        # Put-Call distribution
        ax2 = axes[0, 1]
        option_counts = options_data['Type'].value_counts()
        ax2.pie(option_counts.values, labels=option_counts.index, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Put vs Call Distribution')
        
        # Option prices by moneyness
        ax3 = axes[1, 0]
        
        # Separate calls and puts
        calls = options_data[options_data['Type'] == 'call']
        puts = options_data[options_data['Type'] == 'put']
        
        if not calls.empty:
            ax3.scatter(calls['Moneyness'], calls['Option_Price'], alpha=0.5, label='Calls', color='green')
        if not puts.empty:
            ax3.scatter(puts['Moneyness'], puts['Option_Price'], alpha=0.5, label='Puts', color='red')
        
        ax3.set_title('Option Prices by Moneyness')
        ax3.set_xlabel('Moneyness')
        ax3.set_ylabel('Option Price')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Time decay analysis
        ax4 = axes[1, 1]
        
        # Group by time to expiration
        time_decay = options_data.groupby('Expiration_Days')['Option_Price'].mean()
        ax4.plot(time_decay.index, time_decay.values, marker='o', linewidth=2, color='purple')
        ax4.set_title('Average Option Price by Time to Expiration')
        ax4.set_xlabel('Days to Expiration')
        ax4.set_ylabel('Average Option Price')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/options_analysis.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_pattern_analysis(self, pattern_metrics, save_path=None):
        """Plot pattern analysis results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('MSTR Pattern Analysis', fontsize=16, fontweight='bold')
        
        # Return statistics
        ax1 = axes[0, 0]
        if 'price_patterns' in pattern_metrics:
            stats = pattern_metrics['price_patterns']['return_stats']
            metrics = ['volatility', 'sharpe_ratio', 'sortino_ratio']
            values = [stats[metric] for metric in metrics]
            
            bars = ax1.bar(metrics, values, color=['skyblue', 'lightgreen', 'lightcoral'])
            ax1.set_title('Key Performance Metrics')
            ax1.set_ylabel('Value')
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # Extreme movements
        ax2 = axes[0, 1]
        if 'price_patterns' in pattern_metrics:
            extreme = pattern_metrics['price_patterns']['extreme_movements']
            labels = ['Extreme Up', 'Extreme Down']
            values = [extreme['extreme_up_days'], extreme['extreme_down_days']]
            
            ax2.pie(values, labels=labels, autopct='%1.1f%%', startangle=90, colors=['green', 'red'])
            ax2.set_title('Extreme Movement Distribution')
        
        # Volatility regimes
        ax3 = axes[1, 0]
        if 'volatility_regimes' in pattern_metrics:
            regimes = pattern_metrics['volatility_regimes']
            regime_names = list(regimes.keys())
            frequencies = [regimes[regime]['frequency'] for regime in regime_names]
            
            bars = ax3.bar(regime_names, frequencies, color=['red', 'yellow', 'green'])
            ax3.set_title('Volatility Regime Frequencies')
            ax3.set_ylabel('Frequency')
            ax3.tick_params(axis='x', rotation=45)
        
        # Trend analysis
        ax4 = axes[1, 1]
        if 'trend_patterns' in pattern_metrics:
            trend = pattern_metrics['trend_patterns']['streak_analysis']
            categories = ['Avg Up Streak', 'Max Up Streak', 'Avg Down Streak', 'Max Down Streak']
            values = [trend['avg_up_streak'], trend['max_up_streak'], 
                     trend['avg_down_streak'], trend['max_down_streak']]
            
            colors = ['lightgreen', 'darkgreen', 'lightcoral', 'darkred']
            bars = ax4.bar(categories, values, color=colors)
            ax4.set_title('Trend Persistence Analysis')
            ax4.set_ylabel('Days')
            ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/pattern_analysis.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_interactive_dashboard(self, stock_data, options_data=None, model_results=None):
        """Create interactive Plotly dashboard"""
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Stock Price & Volume', 'Volatility Over Time',
                          'Returns Distribution', 'Model Performance Comparison',
                          'Options Volume by Type', 'Feature Importance'),
            specs=[[{"secondary_y": True}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Stock price and volume
        fig.add_trace(
            go.Scatter(x=stock_data.index, y=stock_data['Close'],
                      mode='lines', name='Close Price', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(x=stock_data.index, y=stock_data['Volume'],
                   name='Volume', opacity=0.3, marker_color='gray'),
            row=1, col=1, secondary_y=True
        )
        
        # Volatility
        returns = stock_data['Close'].pct_change().dropna()
        volatility = returns.rolling(window=20).std() * np.sqrt(252)
        
        fig.add_trace(
            go.Scatter(x=volatility.index, y=volatility,
                      mode='lines', name='20-day Volatility',
                      fill='tonexty', line=dict(color='orange')),
            row=1, col=2
        )
        
        # Returns distribution
        fig.add_trace(
            go.Histogram(x=returns, nbinsx=50, name='Returns Distribution',
                        marker_color='skyblue'),
            row=2, col=1
        )
        
        # Model performance (if available)
        if model_results:
            models = list(model_results.keys())
            rmse_values = [model_results[model]['RMSE'] for model in models]
            
            fig.add_trace(
                go.Bar(x=models, y=rmse_values, name='RMSE by Model',
                      marker_color='lightgreen'),
                row=2, col=2
            )
        
        # Options analysis (if available)
        if options_data is not None:
            option_counts = options_data['Type'].value_counts()
            
            fig.add_trace(
                go.Pie(labels=option_counts.index, values=option_counts.values,
                      name="Options Distribution"),
                row=3, col=1
            )
        
        # Update layout
        fig.update_layout(
            height=1200,
            showlegend=True,
            title_text="MSTR Derivatives Pricing - Interactive Dashboard",
            title_x=0.5
        )
        
        return fig
    
    def save_all_plots(self, stock_data, options_data, iteration_results, 
                      pattern_metrics, feature_importance, regime_data, save_dir="plots"):
        """Save all plots to specified directory"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"Saving all plots to {save_dir}/...")
        
        # Stock analysis
        self.plot_stock_analysis(stock_data, save_dir)
        
        # Model performance
        if iteration_results:
            self.plot_model_performance(iteration_results, save_dir)
        
        # Feature importance
        if feature_importance:
            self.plot_feature_importance(feature_importance, save_dir)
        
        # Volatility regimes
        if regime_data is not None:
            self.plot_volatility_regimes(regime_data, stock_data, save_dir)
        
        # Options analysis
        if options_data is not None:
            self.plot_options_analysis(options_data, save_dir)
        
        # Pattern analysis
        if pattern_metrics:
            self.plot_pattern_analysis(pattern_metrics, save_dir)
        
        print(f"All plots saved to {save_dir}/")

if __name__ == "__main__":
    # Test visualization
    from data_collector import MSTRDataCollector
    
    collector = MSTRDataCollector()
    stock_data = collector.fetch_stock_data()
    options_data = collector.generate_synthetic_options_data()
    
    visualizer = MSTRVisualizer()
    
    # Test basic plots
    visualizer.plot_stock_analysis(stock_data)
    visualizer.plot_options_analysis(options_data)
    
    print("Visualization testing completed!")
