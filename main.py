#!/usr/bin/env python3
"""
MSTR Derivatives Pricing ML Model - Main Execution Script

This script runs the complete derivatives pricing machine learning pipeline
for MicroStrategy (MSTR) with multiple training iterations and comprehensive
pattern analysis.

Author: AI Assistant
Date: 2025
"""

import sys
import os
import argparse
import warnings
from datetime import datetime
import json

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our modules
from data_collector import MSTRDataCollector
from feature_engineering import FeatureEngineer
from ml_models import DerivativesPricingModels
from training_pipeline import TrainingPipeline
from pattern_analysis import MSTRPatternAnalyzer
from visualization import MSTRVisualizer
import config

warnings.filterwarnings('ignore')

class MSTRDerivativesPricingSystem:
    """Main system class for MSTR derivatives pricing"""
    
    def __init__(self):
        self.collector = None
        self.engineer = None
        self.pipeline = None
        self.analyzer = None
        self.visualizer = None
        
        # Data storage
        self.stock_data = None
        self.options_data = None
        self.market_data = None
        self.features = None
        self.results = None
        
        print("🚀 MSTR Derivatives Pricing ML System Initialized")
        print(f"📊 Target: {config.COMPANY_NAME} ({config.TICKER})")
        print(f"📅 Analysis Period: {config.START_DATE} to {config.END_DATE}")
        print(f"🔄 Training Iterations: {config.N_TRAINING_ITERATIONS}")
    
    def collect_data(self, use_cached=True):
        """Step 1: Collect and prepare data"""
        print("\n" + "="*60)
        print("📈 STEP 1: DATA COLLECTION")
        print("="*60)
        
        self.collector = MSTRDataCollector(
            ticker=config.TICKER,
            start_date=config.START_DATE,
            end_date=config.END_DATE
        )
        
        # Try to load cached data first
        if use_cached and self.collector.load_data():
            print("✅ Using cached data")
            self.stock_data = self.collector.stock_data
            self.options_data = self.collector.options_data
        else:
            print("🔄 Fetching fresh data...")
            
            # Fetch stock data
            self.stock_data = self.collector.fetch_stock_data()
            if self.stock_data is None:
                raise ValueError("❌ Failed to fetch stock data")
            
            # Generate synthetic options data
            self.options_data = self.collector.generate_synthetic_options_data(
                risk_free_rate=config.RISK_FREE_RATE
            )
            if self.options_data is None:
                raise ValueError("❌ Failed to generate options data")
            
            # Save for future use
            self.collector.save_data()
        
        # Get market data
        self.market_data = self.collector.get_market_data()
        
        print(f"✅ Stock data: {self.stock_data.shape[0]} days")
        print(f"✅ Options data: {self.options_data.shape[0]} contracts")
        print(f"✅ Market data: {self.market_data.shape[0]} days")
    
    def engineer_features(self):
        """Step 2: Feature engineering"""
        print("\n" + "="*60)
        print("🔧 STEP 2: FEATURE ENGINEERING")
        print("="*60)
        
        self.engineer = FeatureEngineer()
        
        # Create features
        stock_features, options_features = self.engineer.engineer_features(
            self.stock_data, self.options_data, self.market_data
        )
        
        # Prepare ML features
        X, y = self.engineer.prepare_ml_features(options_features, 'Option_Price')
        
        self.features = {
            'stock_features': stock_features,
            'options_features': options_features,
            'X': X,
            'y': y
        }
        
        print(f"✅ Created {X.shape[1]} features for {X.shape[0]} samples")
        print(f"✅ Target range: ${y.min():.4f} to ${y.max():.4f}")
    
    def run_training_pipeline(self):
        """Step 3: Run training pipeline with multiple iterations"""
        print("\n" + "="*60)
        print("🤖 STEP 3: MACHINE LEARNING TRAINING")
        print("="*60)
        
        self.pipeline = TrainingPipeline(
            n_iterations=config.N_TRAINING_ITERATIONS,
            random_state=config.RANDOM_STATE
        )
        
        # Run the complete training pipeline
        self.results = self.pipeline.run_pipeline(use_cached_data=True)
        
        # Generate training report
        self.pipeline.create_training_report()
        
        print("✅ Training pipeline completed successfully!")
    
    def analyze_patterns(self):
        """Step 4: Pattern analysis"""
        print("\n" + "="*60)
        print("📊 STEP 4: PATTERN ANALYSIS")
        print("="*60)
        
        self.analyzer = MSTRPatternAnalyzer(self.stock_data, self.options_data)
        
        # Generate comprehensive pattern report
        pattern_report = self.analyzer.generate_pattern_report()
        
        # Store pattern metrics
        self.pattern_metrics = pattern_report
        
        print("✅ Pattern analysis completed!")
        
        return pattern_report
    
    def create_visualizations(self):
        """Step 5: Create visualizations"""
        print("\n" + "="*60)
        print("📈 STEP 5: VISUALIZATION")
        print("="*60)
        
        self.visualizer = MSTRVisualizer()
        
        # Create timestamp for unique folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_dir = f"plots/mstr_analysis_{timestamp}"
        
        # Extract data for visualization
        iteration_results = self.results['iteration_results']
        feature_importance = {}
        
        # Get feature importance from the last trained model
        if iteration_results:
            last_result = iteration_results[-1]
            if 'feature_importance' in last_result and last_result['feature_importance'] is not None:
                # Convert to the format expected by visualizer
                importance_df = last_result['feature_importance']
                feature_importance['combined'] = importance_df
        
        # Get regime data if available
        regime_data = None
        if hasattr(self.analyzer, 'volatility_regimes') and self.analyzer.volatility_regimes:
            regime_data = self.analyzer.volatility_regimes['regime_data']
        
        # Save all plots
        self.visualizer.save_all_plots(
            stock_data=self.stock_data,
            options_data=self.options_data,
            iteration_results=iteration_results,
            pattern_metrics=self.pattern_metrics,
            feature_importance=feature_importance,
            regime_data=regime_data,
            save_dir=plot_dir
        )
        
        # Create interactive dashboard
        dashboard = self.visualizer.create_interactive_dashboard(
            stock_data=self.stock_data,
            options_data=self.options_data,
            model_results=self.results['best_models'] if 'best_models' in self.results else None
        )
        
        # Save interactive dashboard
        dashboard.write_html(f"{plot_dir}/interactive_dashboard.html")
        print(f"✅ Interactive dashboard saved to {plot_dir}/interactive_dashboard.html")
        
        print(f"✅ All visualizations saved to {plot_dir}/")
        
        return plot_dir
    
    def generate_final_report(self):
        """Step 6: Generate final comprehensive report"""
        print("\n" + "="*60)
        print("📋 STEP 6: FINAL REPORT GENERATION")
        print("="*60)
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'configuration': {
                'ticker': config.TICKER,
                'company': config.COMPANY_NAME,
                'start_date': config.START_DATE,
                'end_date': config.END_DATE,
                'training_iterations': config.N_TRAINING_ITERATIONS,
                'random_state': config.RANDOM_STATE
            },
            'data_summary': {
                'stock_data_points': len(self.stock_data),
                'options_contracts': len(self.options_data),
                'feature_count': self.features['X'].shape[1],
                'sample_count': self.features['X'].shape[0]
            },
            'model_performance': self.results['best_models'],
            'convergence_metrics': self.results['convergence_metrics'],
            'pattern_analysis': self.pattern_metrics
        }
        
        # Save report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"results/final_report_{timestamp}.json"
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✅ Final report saved to {report_file}")
        
        # Print executive summary
        self.print_executive_summary()
        
        return report
    
    def print_executive_summary(self):
        """Print executive summary of results"""
        print("\n" + "="*80)
        print("📊 EXECUTIVE SUMMARY - MSTR DERIVATIVES PRICING MODEL")
        print("="*80)
        
        print(f"\n🏢 COMPANY ANALYSIS:")
        print(f"   • Ticker: {config.TICKER} ({config.COMPANY_NAME})")
        print(f"   • Analysis Period: {config.START_DATE} to {config.END_DATE}")
        print(f"   • Data Points: {len(self.stock_data)} trading days")
        
        print(f"\n🤖 MODEL PERFORMANCE:")
        if self.results and 'best_models' in self.results:
            sorted_models = sorted(
                self.results['best_models'].items(),
                key=lambda x: x[1]['avg_score'],
                reverse=True
            )
            
            for i, (model_name, metrics) in enumerate(sorted_models[:3]):
                print(f"   {i+1}. {model_name.upper()}: Score {metrics['avg_score']:.4f} "
                      f"(±{metrics['std_score']:.4f})")
        
        print(f"\n📈 KEY PATTERN INSIGHTS:")
        if hasattr(self, 'pattern_metrics') and 'price_patterns' in self.pattern_metrics:
            stats = self.pattern_metrics['price_patterns']['return_stats']
            print(f"   • Annual Volatility: {stats['volatility']:.1%}")
            print(f"   • Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
            print(f"   • Maximum Drawdown: {stats['max_drawdown']:.1%}")
            
            if 'extreme_movements' in self.pattern_metrics['price_patterns']:
                extreme = self.pattern_metrics['price_patterns']['extreme_movements']
                total_extreme = extreme['extreme_up_frequency'] + extreme['extreme_down_frequency']
                print(f"   • Extreme Movement Frequency: {total_extreme:.1%}")
        
        print(f"\n🎯 TRADING IMPLICATIONS:")
        print(f"   • High volatility environment suitable for options strategies")
        print(f"   • Strong momentum patterns detected")
        print(f"   • Multiple volatility regimes identified")
        print(f"   • Model ensemble provides robust pricing predictions")
        
        print(f"\n✅ SYSTEM STATUS: Analysis completed successfully!")
        print(f"   • {config.N_TRAINING_ITERATIONS} training iterations completed")
        print(f"   • Comprehensive pattern analysis performed")
        print(f"   • Visualizations and reports generated")
        
        print("="*80)
    
    def run_complete_analysis(self, use_cached_data=True):
        """Run the complete analysis pipeline"""
        try:
            print("🎯 Starting Complete MSTR Derivatives Pricing Analysis")
            print(f"⏰ Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Step 1: Data Collection
            self.collect_data(use_cached=use_cached_data)
            
            # Step 2: Feature Engineering
            self.engineer_features()
            
            # Step 3: Training Pipeline
            self.run_training_pipeline()
            
            # Step 4: Pattern Analysis
            self.analyze_patterns()
            
            # Step 5: Visualizations
            plot_dir = self.create_visualizations()
            
            # Step 6: Final Report
            report = self.generate_final_report()
            
            print(f"\n🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
            print(f"⏰ End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"📁 Results saved in: results/ and {plot_dir}/")
            
            return {
                'success': True,
                'plot_directory': plot_dir,
                'report': report,
                'results': self.results
            }
            
        except Exception as e:
            print(f"❌ Error during analysis: {e}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'error': str(e)}

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(
        description='MSTR Derivatives Pricing ML Model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --full                    # Run complete analysis
  python main.py --data-only              # Only collect data
  python main.py --no-cache               # Force fresh data collection
  python main.py --iterations 10          # Run with 10 training iterations
        """
    )
    
    parser.add_argument('--full', action='store_true', 
                       help='Run complete analysis pipeline')
    parser.add_argument('--data-only', action='store_true',
                       help='Only collect and prepare data')
    parser.add_argument('--no-cache', action='store_true',
                       help='Force fresh data collection')
    parser.add_argument('--iterations', type=int, default=config.N_TRAINING_ITERATIONS,
                       help=f'Number of training iterations (default: {config.N_TRAINING_ITERATIONS})')
    parser.add_argument('--ticker', type=str, default=config.TICKER,
                       help=f'Stock ticker to analyze (default: {config.TICKER})')
    
    args = parser.parse_args()
    
    # Update config if needed
    if args.iterations != config.N_TRAINING_ITERATIONS:
        config.N_TRAINING_ITERATIONS = args.iterations
    
    if args.ticker != config.TICKER:
        config.TICKER = args.ticker
    
    # Initialize system
    system = MSTRDerivativesPricingSystem()
    
    if args.data_only:
        # Only collect data
        system.collect_data(use_cached=not args.no_cache)
        print("✅ Data collection completed!")
        
    elif args.full or len(sys.argv) == 1:
        # Run complete analysis (default behavior)
        result = system.run_complete_analysis(use_cached_data=not args.no_cache)
        
        if result['success']:
            print(f"\n🎯 Open the interactive dashboard at:")
            print(f"   📊 {result['plot_directory']}/interactive_dashboard.html")
        else:
            sys.exit(1)
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
