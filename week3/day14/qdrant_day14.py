import os
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import numpy as np
from sentence_transformers import SentenceTransformer

load_dotenv()

GROQ_API_KEY=os.getenv("GROQ_API_KEY")
QDRANT_URL=os.getenv("QDRANT_URL")
QDRANT_API_KEY=os.getenv("QDRANT_API_KEY")

qdrantClient = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("Connected to Qdrant Cloud !!")

COLLECTION_NAME = "knowledge"
EMBEDDING_SIZE = 384

if qdrantClient.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    qdrantClient.delete_collection(COLLECTION_NAME)

qdrantClient.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE
    )
)

print(f"Created Collection: {COLLECTION_NAME}")
print(f"Vector Size: {EMBEDDING_SIZE}")
print("Distance: COSINE")

with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip()
    ]

print(f"Loaded {len(documents)} documents")

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model ready.")

embeddings = model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding Size: {len(embeddings[0])}")

points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id=i + 1,
        vector=embedding.tolist(),
        payload={
            "text": documents[i]
        }
    )

    points.append(point)

qdrantClient.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"Uploaded {len(points)} documents to Qdrant!")

def search(query, topK=3):
    queryVector = model.encode(query).tolist()

    results = qdrantClient.query_points(
        collection_name=COLLECTION_NAME,
        query=queryVector,
        limit=topK,
        with_payload=True
    ).points

    return results

query = "How many vacation days do I get?"

results = search(query, 3)
print("\n Search results:")

for result in results:
    print(f"Score: {result.score:.3f}")
    if result.payload:
        print(result.payload["text"] if result.payload["text"] else "No data")
    print()

groqClient = Groq(api_key=GROQ_API_KEY)

llmModel = "openai/gpt-oss-120b"

def ask_llm(question, context):
    prompt = f"""
Answer the questio using only the information provided below.

Context:
{context}

Question:
{question}

If the answer is not present in the context, say:
"I don't know based on the provided information."
"""
    response = groqClient.chat.completions.create(model=llmModel, messages=[
        {
            "role": "user",
            "content": prompt
        }
    ])
    return response.choices[0].message.content

question = "How many vacation days do I get?"

results = search(question, topK=3)

context = "\n".join(
    result.payload["text"] if result.payload else ""
    for result in results
)

answer = ask_llm(question, context)

print("\nFinal Answer:")
print(answer)