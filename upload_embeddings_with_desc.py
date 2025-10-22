import os
import json
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models
from dotenv import load_dotenv

# === 1️⃣ Load environment variables ===
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "early-bird-requirements-desc"
JSON_PATH = "requirements.json"

if not OPENAI_API_KEY:
    raise ValueError("❌ OPENAI_API_KEY not found in .env file!")

# === 2️⃣ Define simplified domains with description ===
domains = [
    ("Products", "Everything about products: simple items, prepackaged breakfasts, prices, codes."),
    ("Customers & Orders", "Customer records, authentication, creating and managing orders, blueprints."),
    ("Ordering Interfaces", "All ways of placing and canceling orders: phone, SMS, web."),
    ("Packing & Delivery", "Packing, labeling, delivery routing, confirmations."),
    ("Payment", "Payment records and integration with the payment system."),
    ("Reporting & System", "Business reports, automation, and platform infrastructure."),
]

domain_texts = [f"{name}: {desc}" for name, desc in domains]

# === 3️⃣ Load requirements ===
with open(JSON_PATH, "r", encoding="utf-8") as f:
    requirements = [(int(k), v) for k, v in json.load(f).items()]

print(f"Loaded {len(requirements)} requirements.")

# === 4️⃣ Initialize clients ===
client = OpenAI(api_key=OPENAI_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL)

# === 5️⃣ Generate embeddings function ===
def embed_texts(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [d.embedding for d in response.data]

# === 6️⃣ Embed domains ===
print("Generating embeddings for domains...")
domain_embeddings = embed_texts(domain_texts)

# === 7️⃣ Embed requirements ===
print("Generating embeddings for requirements...")
req_texts = [r[1] for r in requirements]
req_embeddings = []
for i in tqdm(range(0, len(req_texts), 20), desc="Embedding requirements"):
    batch = req_texts[i:i+20]
    req_embeddings.extend(embed_texts(batch))

vector_size = len(req_embeddings[0])
print(f"✅ Vector size: {vector_size}")

# === 8️⃣ Assign each requirement to nearest domain ===
def cosine_similarity(a, b):
    a = np.array(a) / np.linalg.norm(a)
    b = np.array(b) / np.linalg.norm(b)
    return np.dot(a, b)

assignments = []
for (rid, text), req_vec in zip(requirements, req_embeddings):
    sims = [cosine_similarity(req_vec, dvec) for dvec in domain_embeddings]
    best_idx = int(np.argmax(sims))
    best_domain = domains[best_idx][0]
    assignments.append((rid, text, req_vec, best_domain))

# === 9️⃣ Create or recreate collection in Qdrant ===
print(f"Creating collection '{COLLECTION_NAME}'...")
qdrant.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
)

# === 10️⃣ Upload points ===
print("Uploading requirements to Qdrant...")
points = [
    models.PointStruct(
        id=rid,
        vector=vec,
        payload={"requirement": text, "domain": domain}
    )
    for rid, text, vec, domain in assignments
]

qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
print(f"✅ Uploaded {len(points)} points.")

# === 11️⃣ Summary per domain ===
print("\n📋 Domain Mapping Summary:")
domain_groups = {}
for rid, text, vec, domain in assignments:
    domain_groups.setdefault(domain, []).append((rid, text))

for domain, items in domain_groups.items():
    print(f"\n🔹 {domain} ({len(items)} requirements):")
    for rid, text in items:
        print(f"   {rid}. {text}")