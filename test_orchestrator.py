import requests
import json
import time

def test_orchestrator():
    url = "http://localhost:8035/chat"
    
    test_cases = [
        {
            "query": "Show me my pending tasks",
            "expected_system": "slm",
            "context": {"user_id": "test_user"}
        },
        {
            "query": "What is the company policy on remote work?",
            "expected_system": "rag",
            "org_id": "00000000-0000-0000-0000-000000000000" # Placeholder UUID
        },
        {
            "query": "Write a short poem about AI",
            "expected_system": "llm"
        }
    ]
    
    print("Checking if server is up...")
    try:
        requests.get("http://localhost:8035/health", timeout=2)
    except:
        print("Server not running. Please start unified_server.py first.")
        # return # We will assume the user or I will start it.
    
    print("\n=== Testing Orchestrator ===")
    
    for case in test_cases:
        payload = {
            "query": case["query"]
        }
        if "context" in case:
            payload["context"] = case["context"]
        if "org_id" in case:
            payload["org_id"] = case["org_id"]
            
        print(f"\nSending Query: '{case['query']}'")
        try:
            # We assume the server is running or will be running
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                data = response.json()
                print(f"Response System: {data.get('system')}")
                print(f"Response Answer: {data.get('answer')[:100]}...")
                
                if data.get('system') == case['expected_system']:
                    print("OK Routing Correct")
                else:
                    print(f"FAIL Routing Failed (Expected {case['expected_system']})")
            else:
                print(f"FAIL Error: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"FAIL Connection Error: {e}")

if __name__ == "__main__":
    test_orchestrator()
