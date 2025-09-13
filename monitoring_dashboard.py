"""
Real-time Monitoring Dashboard for MSTR Derivatives Pricing System
Provides comprehensive system health monitoring and alerting
"""

import os
import sys
import json
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging
from dataclasses import dataclass, asdict
import psutil
import requests
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import plotly.graph_objs as go
import plotly.utils

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from architecture.service_registry import bootstrap_application, get_service
from architecture.interfaces import IMonitoringService, ILogger

@dataclass
class SystemMetric:
    """System metric data structure"""
    timestamp: datetime
    metric_name: str
    value: float
    unit: str
    tags: Dict[str, str] = None

@dataclass
class Alert:
    """Alert data structure"""
    timestamp: datetime
    severity: str  # critical, warning, info
    message: str
    metric_name: str
    value: float
    threshold: float
    resolved: bool = False

class SystemMonitor:
    """Real-time system monitoring"""
    
    def __init__(self):
        self.metrics_history: List[SystemMetric] = []
        self.alerts: List[Alert] = []
        self.is_monitoring = False
        self.monitor_thread = None
        self.logger = logging.getLogger(__name__)
        
        # Alert thresholds
        self.thresholds = {
            'cpu_usage': 80.0,
            'memory_usage': 85.0,
            'disk_usage': 90.0,
            'response_time': 1.0,  # seconds
            'error_rate': 5.0,  # percentage
            'request_rate': 1000.0  # requests per second
        }
    
    def start_monitoring(self):
        """Start system monitoring"""
        if not self.is_monitoring:
            self.is_monitoring = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            self.logger.info("System monitoring started")
    
    def stop_monitoring(self):
        """Stop system monitoring"""
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        self.logger.info("System monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.is_monitoring:
            try:
                # Collect system metrics
                self._collect_system_metrics()
                
                # Check for alerts
                self._check_alerts()
                
                # Clean up old data
                self._cleanup_old_data()
                
                time.sleep(5)  # Monitor every 5 seconds
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(10)  # Wait longer on error
    
    def _collect_system_metrics(self):
        """Collect system metrics"""
        timestamp = datetime.now()
        
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        self._add_metric('cpu_usage', cpu_percent, '%', timestamp)
        
        # Memory usage
        memory = psutil.virtual_memory()
        self._add_metric('memory_usage', memory.percent, '%', timestamp)
        
        # Disk usage
        disk = psutil.disk_usage('/')
        disk_percent = (disk.used / disk.total) * 100
        self._add_metric('disk_usage', disk_percent, '%', timestamp)
        
        # Network I/O
        network = psutil.net_io_counters()
        self._add_metric('network_bytes_sent', network.bytes_sent, 'bytes', timestamp)
        self._add_metric('network_bytes_recv', network.bytes_recv, 'bytes', timestamp)
        
        # Process metrics (if available)
        try:
            process = psutil.Process()
            self._add_metric('process_memory', process.memory_info().rss / 1024 / 1024, 'MB', timestamp)
            self._add_metric('process_cpu', process.cpu_percent(), '%', timestamp)
        except:
            pass  # Process might not be available
    
    def _add_metric(self, name: str, value: float, unit: str, timestamp: datetime):
        """Add metric to history"""
        metric = SystemMetric(
            timestamp=timestamp,
            metric_name=name,
            value=value,
            unit=unit
        )
        self.metrics_history.append(metric)
    
    def _check_alerts(self):
        """Check for alert conditions"""
        if not self.metrics_history:
            return
        
        # Get latest metrics
        latest_metrics = {}
        for metric in self.metrics_history[-10:]:  # Check last 10 metrics
            latest_metrics[metric.metric_name] = metric.value
        
        # Check each threshold
        for metric_name, threshold in self.thresholds.items():
            if metric_name in latest_metrics:
                value = latest_metrics[metric_name]
                
                # Check if threshold is exceeded
                if value > threshold:
                    # Check if alert already exists and is not resolved
                    existing_alert = None
                    for alert in self.alerts:
                        if (alert.metric_name == metric_name and 
                            not alert.resolved and 
                            (datetime.now() - alert.timestamp).seconds < 300):  # 5 minutes
                            existing_alert = alert
                            break
                    
                    if not existing_alert:
                        # Create new alert
                        severity = 'critical' if value > threshold * 1.5 else 'warning'
                        alert = Alert(
                            timestamp=datetime.now(),
                            severity=severity,
                            message=f"{metric_name} is {value:.1f}{self._get_unit(metric_name)}, exceeding threshold of {threshold:.1f}",
                            metric_name=metric_name,
                            value=value,
                            threshold=threshold
                        )
                        self.alerts.append(alert)
                        self.logger.warning(f"Alert triggered: {alert.message}")
    
    def _get_unit(self, metric_name: str) -> str:
        """Get unit for metric"""
        units = {
            'cpu_usage': '%',
            'memory_usage': '%',
            'disk_usage': '%',
            'response_time': 's',
            'error_rate': '%',
            'request_rate': 'req/s'
        }
        return units.get(metric_name, '')
    
    def _cleanup_old_data(self):
        """Clean up old metrics and alerts"""
        cutoff_time = datetime.now() - timedelta(hours=24)
        
        # Keep only last 24 hours of metrics
        self.metrics_history = [
            m for m in self.metrics_history 
            if m.timestamp > cutoff_time
        ]
        
        # Keep only last 7 days of alerts
        alert_cutoff = datetime.now() - timedelta(days=7)
        self.alerts = [
            a for a in self.alerts 
            if a.timestamp > alert_cutoff
        ]
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get metrics summary for dashboard"""
        if not self.metrics_history:
            return {}
        
        # Get latest metrics
        latest_metrics = {}
        for metric in self.metrics_history[-10:]:
            latest_metrics[metric.metric_name] = metric.value
        
        # Calculate averages for last hour
        hour_ago = datetime.now() - timedelta(hours=1)
        recent_metrics = [
            m for m in self.metrics_history 
            if m.timestamp > hour_ago
        ]
        
        averages = {}
        for metric in recent_metrics:
            if metric.metric_name not in averages:
                averages[metric.metric_name] = []
            averages[metric.metric_name].append(metric.value)
        
        for name, values in averages.items():
            averages[name] = sum(values) / len(values) if values else 0
        
        return {
            'latest': latest_metrics,
            'averages': averages,
            'alerts_count': len([a for a in self.alerts if not a.resolved]),
            'total_metrics': len(self.metrics_history)
        }
    
    def get_chart_data(self, metric_name: str, hours: int = 24) -> Dict[str, Any]:
        """Get chart data for specific metric"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        metric_data = [
            m for m in self.metrics_history 
            if m.metric_name == metric_name and m.timestamp > cutoff_time
        ]
        
        if not metric_data:
            return {'x': [], 'y': []}
        
        # Sort by timestamp
        metric_data.sort(key=lambda x: x.timestamp)
        
        return {
            'x': [m.timestamp.isoformat() for m in metric_data],
            'y': [m.value for m in metric_data],
            'name': metric_name,
            'unit': metric_data[0].unit if metric_data else ''
        }

# Flask application for dashboard
app = Flask(__name__)
app.config['SECRET_KEY'] = 'mstr-monitoring-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global monitor instance
monitor = SystemMonitor()

@app.route('/')
def dashboard():
    """Main dashboard page"""
    return render_template('dashboard.html')

@app.route('/api/metrics')
def get_metrics():
    """Get current metrics"""
    return jsonify(monitor.get_metrics_summary())

@app.route('/api/metrics/<metric_name>')
def get_metric_chart(metric_name):
    """Get chart data for specific metric"""
    hours = request.args.get('hours', 24, type=int)
    return jsonify(monitor.get_chart_data(metric_name, hours))

@app.route('/api/alerts')
def get_alerts():
    """Get current alerts"""
    alerts_data = [asdict(alert) for alert in monitor.alerts[-50:]]  # Last 50 alerts
    return jsonify(alerts_data)

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    summary = monitor.get_metrics_summary()
    
    # Determine health status
    latest = summary.get('latest', {})
    alerts_count = summary.get('alerts_count', 0)
    
    status = 'healthy'
    if alerts_count > 0:
        status = 'warning'
    if latest.get('cpu_usage', 0) > 95 or latest.get('memory_usage', 0) > 95:
        status = 'critical'
    
    return jsonify({
        'status': status,
        'timestamp': datetime.now().isoformat(),
        'metrics': summary
    })

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('status', {'message': 'Connected to monitoring dashboard'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

def broadcast_metrics():
    """Broadcast metrics to connected clients"""
    while True:
        try:
            summary = monitor.get_metrics_summary()
            socketio.emit('metrics_update', summary)
            time.sleep(5)  # Broadcast every 5 seconds
        except Exception as e:
            print(f"Error broadcasting metrics: {e}")
            time.sleep(10)

def main():
    """Main monitoring dashboard execution"""
    print("🚀 MSTR DERIVATIVES PRICING - MONITORING DASHBOARD")
    print("="*60)
    print("📊 Real-time System Monitoring & Alerting")
    print("📅 Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("="*60)
    
    # Start monitoring
    monitor.start_monitoring()
    
    # Start metrics broadcasting in background
    broadcast_thread = threading.Thread(target=broadcast_metrics, daemon=True)
    broadcast_thread.start()
    
    try:
        print("🌐 Starting monitoring dashboard...")
        print("   Dashboard: http://localhost:5000")
        print("   API Health: http://localhost:5000/api/health")
        print("   Metrics API: http://localhost:5000/api/metrics")
        print("\n📊 Monitoring active - Press Ctrl+C to stop")
        
        # Run Flask app
        socketio.run(app, host='0.0.0.0', port=5000, debug=False)
        
    except KeyboardInterrupt:
        print("\n🛑 Stopping monitoring dashboard...")
    finally:
        monitor.stop_monitoring()
        print("✅ Monitoring dashboard stopped")

if __name__ == "__main__":
    main()
