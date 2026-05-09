import json
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer("all-MiniLM-L6-v2")  # fast, free, good enough

def build_index():
    with open("catalog.json") as f:
        catalog = json.load(f)

    texts = [
        f"{item['name']}. {item['description']}. Type: {item['test_type']}"
        for item in catalog
    ]

    embeddings = MODEL.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "faiss.index")
    with open("catalog_meta.pkl", "wb") as f:
        pickle.dump(catalog, f)

    print(f"Index built with {len(catalog)} items.")

def load_index():
    index = faiss.read_index("faiss.index")
    with open("catalog_meta.pkl", "rb") as f:
        catalog = pickle.load(f)
    return index, catalog

def search(query: str, top_k: int = 15):
    index, catalog = load_index()
    vec = MODEL.encode([query]).astype("float32")
    _, indices = index.search(vec, top_k)
    return [catalog[i] for i in indices[0] if i < len(catalog)]

if __name__ == "__main__":
    build_index()