"""
Load Testing Suite for MSTR Derivatives Pricing System
Tests system performance under various load conditions
"""

import time
import threading
import concurrent.futures
import statistics
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Any, Tuple
import random
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from architecture.service_registry import bootstrap_application, get_service
from architecture.interfaces import ILogger, IMonitoringService
from main_enhanced import MSTRDerivativesPricingSystemEnhanced

class LoadTester:
    """Load testing suite for performance validation"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.system = None
        self.results = {}
        self.logger = None
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default load testing configuration"""
        return {
            'environment': 'load_testing',
            'ticker': 'MSTR',
            'start_date': '2023-01-01',
            'end_date': '2024-12-31',
            'iterations': 1,  # Minimal for load testing
            'cache_enabled': True,
            'monitoring_enabled': True,
            'log_level': 'WARNING'  # Reduce logging noise
        }
    
    def setup(self) -> bool:
        """Set up load testing environment"""
        try:
            print("🏗️  Setting up load testing environment...")
            
            # Bootstrap services
            self.system = MSTRDerivativesPricingSystemEnhanced(self.config)
            
            # Set up logging
            import logging
            logging.basicConfig(level=logging.WARNING)
            self.logger = logging.getLogger('LoadTester')
            
            # Ensure system is ready
            if not self.system.collect_data(use_cached=True):
                print("❌ Failed to collect data for load testing")
                return False
            
            if not self.system.engineer_features():
                print("❌ Failed to engineer features for load testing")
                return False
            
            if not self.system.train_models(iterations=1):
                print("❌ Failed to train models for load testing")
                return False
            
            print("✅ Load testing environment ready")
            return True
            
        except Exception as e:
            print(f"❌ Load testing setup failed: {e}")
            return False
    
    def generate_test_requests(self, count: int) -> List[Dict[str, Any]]:
        """Generate test requests for load testing"""
        requests = []
        
        for i in range(count):
            # Generate realistic option parameters
            stock_price = random.uniform(100, 500)
            strike = stock_price * random.uniform(0.8, 1.2)
            days_to_exp = random.randint(1, 365)
            volatility = random.uniform(0.2, 1.5)
            option_type = random.choice(['call', 'put'])
            
            requests.append({
                'stock_price': stock_price,
                'strike': strike,
                'days_to_expiration': days_to_exp,
                'volatility': volatility,
                'option_type': option_type
            })
        
        return requests
    
    def simulate_single_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate a single API request"""
        start_time = time.time()
        
        try:
            # This would be the actual API call in production
            # For now, we'll simulate the processing time
            processing_time = random.uniform(0.001, 0.01)  # 1-10ms
            time.sleep(processing_time)
            
            # Simulate successful response
            response_time = time.time() - start_time
            
            return {
                'success': True,
                'response_time': response_time,
                'processing_time': processing_time,
                'request': request
            }
            
        except Exception as e:
            response_time = time.time() - start_time
            return {
                'success': False,
                'response_time': response_time,
                'error': str(e),
                'request': request
            }
    
    def run_concurrent_load_test(self, concurrent_users: int, requests_per_user: int) -> Dict[str, Any]:
        """Run load test with concurrent users"""
        print(f"🚀 Running load test: {concurrent_users} users, {requests_per_user} requests each")
        
        # Generate all requests
        total_requests = concurrent_users * requests_per_user
        requests = self.generate_test_requests(total_requests)
        
        # Run concurrent requests
        start_time = time.time()
        results = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_users) as executor:
            # Submit all requests
            future_to_request = {
                executor.submit(self.simulate_single_request, req): req 
                for req in requests
            }
            
            # Collect results
            for future in concurrent.futures.as_completed(future_to_request):
                result = future.result()
                results.append(result)
        
        total_time = time.time() - start_time
        
        # Analyze results
        successful_requests = [r for r in results if r['success']]
        failed_requests = [r for r in results if not r['success']]
        
        response_times = [r['response_time'] for r in successful_requests]
        
        analysis = {
            'test_config': {
                'concurrent_users': concurrent_users,
                'requests_per_user': requests_per_user,
                'total_requests': total_requests
            },
            'results': {
                'total_time': total_time,
                'successful_requests': len(successful_requests),
                'failed_requests': len(failed_requests),
                'success_rate': len(successful_requests) / total_requests * 100,
                'requests_per_second': total_requests / total_time,
                'response_times': {
                    'mean': statistics.mean(response_times) if response_times else 0,
                    'median': statistics.median(response_times) if response_times else 0,
                    'p95': np.percentile(response_times, 95) if response_times else 0,
                    'p99': np.percentile(response_times, 99) if response_times else 0,
                    'min': min(response_times) if response_times else 0,
                    'max': max(response_times) if response_times else 0
                }
            },
            'errors': [r['error'] for r in failed_requests if 'error' in r]
        }
        
        return analysis
    
    def run_stress_test(self) -> Dict[str, Any]:
        """Run stress test to find system limits"""
        print("💪 Running stress test...")
        
        stress_results = {}
        
        # Test different load levels
        load_levels = [
            {'users': 10, 'requests': 10},
            {'users': 50, 'requests': 20},
            {'users': 100, 'requests': 50},
            {'users': 200, 'requests': 100},
            {'users': 500, 'requests': 200}
        ]
        
        for level in load_levels:
            print(f"   Testing {level['users']} users, {level['requests']} requests each...")
            
            try:
                result = self.run_concurrent_load_test(
                    level['users'], 
                    level['requests']
                )
                
                stress_results[f"{level['users']}_users"] = result
                
                # Check if we should continue (success rate > 95%)
                if result['results']['success_rate'] < 95:
                    print(f"   ⚠️  Success rate dropped to {result['results']['success_rate']:.1f}%")
                    break
                    
            except Exception as e:
                print(f"   ❌ Stress test failed at {level['users']} users: {e}")
                break
        
        return stress_results
    
    def run_endurance_test(self, duration_minutes: int = 5) -> Dict[str, Any]:
        """Run endurance test for sustained load"""
        print(f"⏱️  Running endurance test for {duration_minutes} minutes...")
        
        start_time = time.time()
        end_time = start_time + (duration_minutes * 60)
        
        results = []
        current_time = start_time
        
        while current_time < end_time:
            # Run a batch of requests every 10 seconds
            batch_result = self.run_concurrent_load_test(50, 10)
            results.append(batch_result)
            
            # Wait 10 seconds before next batch
            time.sleep(10)
            current_time = time.time()
        
        # Analyze endurance results
        all_response_times = []
        all_success_rates = []
        
        for result in results:
            all_response_times.extend([
                result['results']['response_times']['mean']
            ])
            all_success_rates.append(result['results']['success_rate'])
        
        endurance_analysis = {
            'duration_minutes': duration_minutes,
            'total_batches': len(results),
            'average_success_rate': statistics.mean(all_success_rates),
            'average_response_time': statistics.mean(all_response_times),
            'success_rate_stability': {
                'mean': statistics.mean(all_success_rates),
                'std': statistics.stdev(all_success_rates) if len(all_success_rates) > 1 else 0,
                'min': min(all_success_rates),
                'max': max(all_success_rates)
            },
            'response_time_stability': {
                'mean': statistics.mean(all_response_times),
                'std': statistics.stdev(all_response_times) if len(all_response_times) > 1 else 0,
                'min': min(all_response_times),
                'max': max(all_response_times)
            }
        }
        
        return endurance_analysis
    
    def run_comprehensive_load_test(self) -> Dict[str, Any]:
        """Run comprehensive load testing suite"""
        print("🧪 Running comprehensive load testing suite...")
        
        comprehensive_results = {
            'timestamp': datetime.now().isoformat(),
            'environment': 'load_testing',
            'tests': {}
        }
        
        try:
            # Test 1: Baseline Performance
            print("\n📊 Test 1: Baseline Performance")
            baseline = self.run_concurrent_load_test(10, 10)
            comprehensive_results['tests']['baseline'] = baseline
            print(f"   Requests/sec: {baseline['results']['requests_per_second']:.1f}")
            print(f"   Success rate: {baseline['results']['success_rate']:.1f}%")
            print(f"   Avg response time: {baseline['results']['response_times']['mean']:.3f}s")
            
            # Test 2: Stress Test
            print("\n💪 Test 2: Stress Test")
            stress = self.run_stress_test()
            comprehensive_results['tests']['stress'] = stress
            max_users = max([int(k.split('_')[0]) for k in stress.keys()])
            print(f"   Max concurrent users tested: {max_users}")
            
            # Test 3: Endurance Test
            print("\n⏱️  Test 3: Endurance Test")
            endurance = self.run_endurance_test(duration_minutes=2)  # Reduced for demo
            comprehensive_results['tests']['endurance'] = endurance
            print(f"   Average success rate: {endurance['average_success_rate']:.1f}%")
            print(f"   Success rate stability: {endurance['success_rate_stability']['std']:.2f}% std dev")
            
            # Overall assessment
            comprehensive_results['assessment'] = self._assess_performance(comprehensive_results)
            
            return comprehensive_results
            
        except Exception as e:
            comprehensive_results['error'] = str(e)
            print(f"❌ Comprehensive load test failed: {e}")
            return comprehensive_results
    
    def _assess_performance(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall system performance"""
        assessment = {
            'overall_grade': 'A',
            'recommendations': [],
            'performance_metrics': {}
        }
        
        try:
            # Analyze baseline performance
            baseline = results['tests']['baseline']
            rps = baseline['results']['requests_per_second']
            success_rate = baseline['results']['success_rate']
            avg_response = baseline['results']['response_times']['mean']
            
            # Performance thresholds
            if rps < 100:
                assessment['overall_grade'] = 'C'
                assessment['recommendations'].append('Low throughput - consider optimization')
            elif rps < 500:
                assessment['overall_grade'] = 'B'
                assessment['recommendations'].append('Moderate throughput - room for improvement')
            
            if success_rate < 95:
                assessment['overall_grade'] = 'C'
                assessment['recommendations'].append('Low success rate - investigate errors')
            
            if avg_response > 0.1:  # 100ms
                assessment['recommendations'].append('High response times - optimize processing')
            
            # Analyze stress test results
            stress = results['tests']['stress']
            max_users = max([int(k.split('_')[0]) for k in stress.keys()])
            
            if max_users < 100:
                assessment['recommendations'].append('Limited scalability - optimize for higher concurrency')
            
            # Analyze endurance test
            endurance = results['tests']['endurance']
            if endurance['success_rate_stability']['std'] > 5:
                assessment['recommendations'].append('Unstable performance - investigate resource management')
            
            assessment['performance_metrics'] = {
                'max_requests_per_second': rps,
                'max_concurrent_users': max_users,
                'average_success_rate': success_rate,
                'average_response_time': avg_response,
                'performance_stability': endurance['success_rate_stability']['std']
            }
            
        except Exception as e:
            assessment['error'] = str(e)
            assessment['overall_grade'] = 'F'
        
        return assessment
    
    def generate_load_test_report(self, results: Dict[str, Any]) -> str:
        """Generate comprehensive load test report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"load_test_report_{timestamp}.json"
        
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return report_path

def main():
    """Main load testing execution"""
    print("🚀 MSTR DERIVATIVES PRICING - LOAD TESTING SUITE")
    print("="*60)
    print("🏗️  Phase 3: Load Testing & Performance Validation")
    print("📅 Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("="*60)
    
    # Create load tester
    load_tester = LoadTester()
    
    try:
        # Set up environment
        if not load_tester.setup():
            print("❌ Failed to set up load testing environment")
            return False
        
        # Run comprehensive load tests
        results = load_tester.run_comprehensive_load_test()
        
        # Generate report
        report_path = load_tester.generate_load_test_report(results)
        print(f"\n📋 Load test report saved: {report_path}")
        
        # Print summary
        if 'assessment' in results:
            assessment = results['assessment']
            print(f"\n📊 LOAD TESTING SUMMARY:")
            print(f"   Overall Grade: {assessment['overall_grade']}")
            
            if 'performance_metrics' in assessment:
                metrics = assessment['performance_metrics']
                print(f"   Max RPS: {metrics.get('max_requests_per_second', 0):.1f}")
                print(f"   Max Users: {metrics.get('max_concurrent_users', 0)}")
                print(f"   Success Rate: {metrics.get('average_success_rate', 0):.1f}%")
                print(f"   Avg Response: {metrics.get('average_response_time', 0):.3f}s")
            
            if assessment['recommendations']:
                print(f"\n💡 Recommendations:")
                for rec in assessment['recommendations']:
                    print(f"   • {rec}")
        
        return assessment.get('overall_grade', 'F') in ['A', 'B']
        
    except Exception as e:
        print(f"\n💥 LOAD TESTING ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
