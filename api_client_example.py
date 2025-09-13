"""
MSTR Derivatives Pricing API Client Example
Demonstrates how to use the production API for live trading
"""

import requests
import json
from datetime import datetime

class MSTRPricingClient:
    def __init__(self, base_url="http://localhost:5000"):
        self.base_url = base_url
        
    def health_check(self):
        """Check API health"""
        try:
            response = requests.get(f"{self.base_url}/health")
            return response.json()
        except Exception as e:
            return {'error': str(e)}
    
    def price_single_option(self, stock_price, strike, days_to_exp, volatility, option_type='call'):
        """Price a single option"""
        try:
            data = {
                'stock_price': stock_price,
                'strike': strike,
                'days_to_expiration': days_to_exp,
                'volatility': volatility,
                'option_type': option_type
            }
            
            response = requests.post(f"{self.base_url}/price", json=data)
            return response.json()
        except Exception as e:
            return {'error': str(e)}
    
    def price_multiple_options(self, options_list):
        """Price multiple options"""
        try:
            data = {'options': options_list}
            response = requests.post(f"{self.base_url}/batch_price", json=data)
            return response.json()
        except Exception as e:
            return {'error': str(e)}
    
    def get_model_info(self):
        """Get model information"""
        try:
            response = requests.get(f"{self.base_url}/model_info")
            return response.json()
        except Exception as e:
            return {'error': str(e)}

def demonstrate_api_usage():
    """Demonstrate API usage with real examples"""
    
    print("🌐 MSTR DERIVATIVES PRICING API - CLIENT DEMONSTRATION")
    print("="*70)
    
    client = MSTRPricingClient()
    
    # 1. Health Check
    print("\n🏥 Health Check:")
    health = client.health_check()
    print(f"   Status: {health.get('status', 'unknown')}")
    
    # 2. Model Info
    print("\n📊 Model Information:")
    model_info = client.get_model_info()
    if 'error' not in model_info:
        perf = model_info['performance']
        print(f"   Model: {model_info['model_type']}")
        print(f"   R² Score: {perf['r2_score']:.4f}")
        print(f"   MAPE: {perf['mape']:.2f}%")
        print(f"   Status: {model_info['status']}")
    
    # 3. Single Option Pricing
    print("\n💰 Single Option Pricing Examples:")
    
    examples = [
        {
            'name': 'MSTR $200 Call (30 days, 85% vol)',
            'stock_price': 200.0,
            'strike': 200.0,
            'days_to_exp': 30,
            'volatility': 0.85,
            'option_type': 'call'
        },
        {
            'name': 'MSTR $180 Put (45 days, 75% vol)',
            'stock_price': 200.0,
            'strike': 180.0,
            'days_to_exp': 45,
            'volatility': 0.75,
            'option_type': 'put'
        }
    ]
    
    for example in examples:
        result = client.price_single_option(
            example['stock_price'],
            example['strike'], 
            example['days_to_exp'],
            example['volatility'],
            example['option_type']
        )
        
        if 'error' not in result:
            print(f"   • {example['name']}: ${result['option_price']:.2f}")
        else:
            print(f"   • {example['name']}: ERROR - {result['error']}")
    
    # 4. Batch Pricing
    print("\n📦 Batch Option Pricing:")
    
    batch_options = [
        {
            'stock_price': 200.0,
            'strike': 190.0,
            'days_to_expiration': 30,
            'volatility': 0.80,
            'option_type': 'put'
        },
        {
            'stock_price': 200.0,
            'strike': 210.0,
            'days_to_expiration': 30,
            'volatility': 0.80,
            'option_type': 'call'
        },
        {
            'stock_price': 200.0,
            'strike': 220.0,
            'days_to_expiration': 60,
            'volatility': 0.90,
            'option_type': 'call'
        }
    ]
    
    batch_result = client.price_multiple_options(batch_options)
    
    if 'error' not in batch_result:
        print(f"   Total Options: {batch_result['total_options']}")
        print(f"   Successful: {batch_result['successful']}")
        
        for result in batch_result['results']:
            if result['status'] == 'success':
                params = result['parameters']
                print(f"   • ${params['strike']} {params['option_type'].upper()}: ${result['option_price']:.2f}")
    
    print("\n✅ API demonstration completed!")
    
def show_integration_examples():
    """Show integration examples for different use cases"""
    
    print("\n🔧 INTEGRATION EXAMPLES")
    print("="*50)
    
    print("\n1. 🐍 Python Integration:")
    print("""
import requests

# Price MSTR option
response = requests.post('http://localhost:5000/price', json={
    'stock_price': 200.0,
    'strike': 210.0,
    'days_to_expiration': 30,
    'volatility': 0.85,
    'option_type': 'call'
})

price = response.json()['option_price']
print(f"Option Price: ${price:.2f}")
    """)
    
    print("\n2. 📊 Excel/VBA Integration:")
    print("""
Sub PriceMSTROption()
    Dim http As Object
    Set http = CreateObject("MSXML2.XMLHTTP")
    
    Dim url As String
    url = "http://localhost:5000/price"
    
    Dim jsonData As String
    jsonData = "{"stock_price": 200.0, "strike": 210.0, "days_to_expiration": 30, "volatility": 0.85, "option_type": "call"}"
    
    http.Open "POST", url, False
    http.setRequestHeader "Content-Type", "application/json"
    http.send jsonData
    
    MsgBox "Option Price: " & http.responseText
End Sub
    """)
    
    print("\n3. 🌐 JavaScript Integration:")
    print("""
async function priceMSTROption() {
    const response = await fetch('http://localhost:5000/price', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            stock_price: 200.0,
            strike: 210.0,
            days_to_expiration: 30,
            volatility: 0.85,
            option_type: 'call'
        })
    });
    
    const result = await response.json();
    console.log(`Option Price: $${result.option_price}`);
}
    """)
    
    print("\n4. 📱 Mobile App Integration:")
    print("""
// Swift (iOS)
let url = URL(string: "http://localhost:5000/price")!
var request = URLRequest(url: url)
request.httpMethod = "POST"
request.setValue("application/json", forHTTPHeaderField: "Content-Type")

let parameters = [
    "stock_price": 200.0,
    "strike": 210.0,
    "days_to_expiration": 30,
    "volatility": 0.85,
    "option_type": "call"
]

request.httpBody = try JSONSerialization.data(withJSONObject: parameters)
    """)

if __name__ == "__main__":
    print("⚠️  NOTE: This client example requires the API server to be running.")
    print("   Start the API server first with: python3 production_api.py")
    print("   Then run this client in a separate terminal.")
    print()
    
    # Uncomment the following lines to run the demonstration
    # (requires API server to be running)
    
    # demonstrate_api_usage()
    show_integration_examples()
    
    print("\n🚀 Ready for integration into your trading systems!")
    print("📞 API Endpoints available at: http://localhost:5000")
