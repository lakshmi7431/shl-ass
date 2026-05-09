# test_traces.py
import requests
import json

BASE = "http://localhost:8000"

def run_trace(conversation):
    history = []
    for turn in conversation:
        history.append({"role": "user", "content": turn})
        resp = requests.post(f"{BASE}/chat", json={"messages": history})
        result = resp.json()
        print(f"User: {turn}")
        print(f"Agent: {result['reply']}")
        print(f"Recs: {[r['name'] for r in result['recommendations']]}")
        print("---")
        history.append({"role": "assistant", "content": result["reply"]})
        if result["end_of_conversation"]:
            break

# Example trace
run_trace([
    "I need to hire a Java developer",
    "Mid-level, around 4 years experience",
    "They also need to work with business stakeholders"
])