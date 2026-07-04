import re
import os
import json
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# Config
# -------------------------
COLLECTION_NAME = "disease_docs"
DOC_PATH = "./docs/disease_docs.txt"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"  # 768-dim
# -------------------------

# Load model
model = SentenceTransformer(EMBEDDING_MODEL)

# Connect to Qdrant
client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"]
)

def load_chunks(path):
    """
    Split disease docs into usable chunks.
    """
    with open(path, "r") as f:
        text = f.read()

    # Split sentences
    sentences = re.split(r"(?<=[.!?]) +", text)
    chunks = [s.strip() for s in sentences if len(s.strip()) > 25]
    return chunks

def upload_chunks():
    chunks = load_chunks(DOC_PATH)

    print(f"📄 Loaded {len(chunks)} text chunks")

    points = []
    for idx, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()

        points.append(
            PointStruct(
                id=idx + 1,
                vector=embedding,
                payload={
                    "text": chunk,
                    "chunk_id": idx + 1,
                    "source": "disease_docs"
                }
            )
        )

    print(f"⬆️ Uploading {len(points)} points to Qdrant…")

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("🎉 Done! Disease documents indexed successfully.")

if __name__ == "__main__":
    upload_chunks()