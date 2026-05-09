import json
import os
import pickle
import numpy as np

CATALOG = None

def load_catalog():
    global CATALOG
    if CATALOG is None:
        with open("catalog.json", "r", encoding="utf-8") as f:
            CATALOG = json.load(f)
    return CATALOG

def simple_search(query: str, top_k: int = 15):
    catalog = load_catalog()
    query_words = set(query.lower().split())
    
    scores = []
    for i, item in enumerate(catalog):
        text = f"{item['name']} {item['description']} {item['test_type']}".lower()
        text_words = set(text.split())
        # Score = number of matching words
        score = len(query_words & text_words)
        # Bonus for name match
        if any(w in item['name'].lower() for w in query_words):
            score += 5
        scores.append((score, i))
    
    scores.sort(reverse=True)
    return [catalog[i] for _, i in scores[:top_k]]

# Keep same function name so agent.py works unchanged
def search(query: str, top_k: int = 15):
    return simple_search(query, top_k)