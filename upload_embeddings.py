import json
import os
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
COLLECTION_NAME = "early-bird-requirements"
JSON_PATH = "requirements.json"

if not OPENAI_API_KEY:
    raise ValueError("❌ OPENAI_API_KEY not found in .env file!")

# === 2️⃣ Domain headings ===
heading_map = {
    0: "Company Products and Services",
    1: "Placing an Order on the Phone",
    2: "Packaging an Order",
    3: "Delivering an Order",
    4: "Status Inquiry",
    5: "Canceling an Order",
    6: "Automation of Existing Processes",
    7: "Placing and Canceling an Order by Text Message",
    8: "Payment",
    9: "Business Reporting",
}

# === 3️⃣ Load requirements ===
with open(JSON_PATH, "r", encoding="utf-8") as f:
    requirements = [(int(k), v) for k, v in json.load(f).items()]
print(f"Loaded {len(requirements)} requirements.")

# === 4️⃣ Initialize clients ===
client = OpenAI(api_key=OPENAI_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL)

# === 5️⃣ Generate embeddings ===
def embed_texts(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [d.embedding for d in response.data]

print("Generating embeddings for domain headings...")
heading_texts = list(heading_map.values())
heading_embeddings = embed_texts(heading_texts)

print("Generating embeddings for requirements...")
req_texts = [r[1] for r in requirements]
req_embeddings = []
for i in tqdm(range(0, len(req_texts), 20), desc="Embedding requirements"):
    batch = req_texts[i:i+20]
    req_embeddings.extend(embed_texts(batch))

vector_size = len(req_embeddings[0])
print(f"✅ Vector size: {vector_size}")

# === 6️⃣ Assign each requirement to nearest domain ===
def cosine_similarity(a, b):
    a = np.array(a) / np.linalg.norm(a)
    b = np.array(b) / np.linalg.norm(b)
    return np.dot(a, b)

assignments = []
for (rid, req_text), req_vec in zip(requisites := requirements, req_embeddings):
    sims = [cosine_similarity(req_vec, hvec) for hvec in heading_embeddings]
    best_idx = int(np.argmax(sims))
    best_heading = heading_map[best_idx]
    assignments.append((rid, req_text, req_vec, best_heading))

# === 7️⃣ Create or recreate collection ===
print(f"Creating collection '{COLLECTION_NAME}'...")
qdrant.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
)

# === 8️⃣ Upload points ===
print("Uploading requirements to Qdrant...")
points = [
    models.PointStruct(
        id=rid,
        vector=vec,
        payload={"requirement": text, "domain": heading}
    )
    for rid, text, vec, heading in assignments
]

qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
print(f"✅ Uploaded {len(points)} points.")

# === 9️⃣ Summary per domain ===
print("\n📋 Domain Mapping Summary:")
domain_groups = {}
for rid, text, vec, heading in assignments:
    domain_groups.setdefault(heading, []).append((rid, text))

for heading, items in domain_groups.items():
    print(f"\n🔹 {heading} ({len(items)} requirements):")
    for rid, text in items:
        print(f"   {rid}. {text}")