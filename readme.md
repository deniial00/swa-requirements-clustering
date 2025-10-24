# EarlyBird Requirements Vector DB

This repository contains the EarlyBird breakfast delivery requirements and a pipeline to embed, upload, and visualize them in Qdrant using OpenAI embeddings.

## Project Structure

```
.
├── .env                          # Environment variables (OpenAI API key, Qdrant URL)
├── requirements.json             # JSON file with 44 EarlyBird requirements
├── upload_embeddings.py          # Script to upload requirements without domain descriptions
├── upload_embeddings_with_desc.py # Script to upload requirements with domain descriptions
├── readme.md                     # This file
└── qdrant_storage/               # Local storage for Qdrant
```

##  Setup

1. Start Qdrant-instance for storing vectors:

```bash
docker run -p 6333:6333 -p 6334:6334 -v "$(pwd)/qdrant_storage:/qdrant/storage:z" qdrant/qdrant
```

2.	Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3.	Install dependencies:

```bash
pip install --upgrade pip
pip install openai qdrant-client tqdm numpy python-dotenv
```

4.	Create .env with:

```md
OPENAI_API_KEY=sk-your-openai-key
QDRANT_URL=http://localhost:6333
```

##  Upload Requirements

There are two scripts:
1.	Basic upload: upload_embeddings.py
2.	Upload with domain descriptions (recommended): upload_embeddings_with_desc.py

Run:

```bash
source .venv/bin/activate
python upload_embeddings_with_desc.py
```
- Creates/recreates a Qdrant collection: early-bird-requirements
- Embeds each requirement using OpenAI embeddings (text-embedding-3-small)
- Assigns each requirement to a semantic domain
- Uploads embeddings with payload { "requirement": <text>, "domain": <domain> }

##  Domains Used

Domain	Description
Products	Product catalog: simple items, prepackaged breakfasts, prices, codes
Customers & Orders	Customer records, authentication, creating/managing orders, blueprints
Ordering Interfaces	Ways of placing/canceling orders: phone, SMS, web
Packing & Delivery	Packing, labeling, delivery routing, confirmations
Payment	Payment records, integration with payment system
Reporting & System	Business reports, automation, and platform infrastructure

## Visualize in Qdrant

You can visualize the requirements in 2D and color points by domain using the Qdrant dashboard or API.

Example JSON payload for visualization:

{
  "limit": 500,
  "color_by": {
    "payload": "domain"
  }
}

- limit → max number of points
- color_by.payload → uses the domain field for coloring
- Paste this JSON in the Try Me! section of the Qdrant Dashboard under your collection.


![](img/visualisation-with-desc.png)

Each point represents a requirement and is colored by its assigned domain.
