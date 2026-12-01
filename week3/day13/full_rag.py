import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer


embeddingModel = SentenceTransformer("all-MiniLM-L6-v2") #384
load_dotenv()
myApiKey = os.getenv("GROQ_API_KEY")

if not myApiKey:
    raise ValueError("API Key Not Found.")

client = Groq(api_key=myApiKey)
groqModel = "openai/gpt-oss-120b"

documents = [
    "Employees receive 24 days of paid leave per year.",
    "Employees work from the office on Tuesday, Wednesday and Thursday.",
    "Monday and Friday are optional work-from-home days.",
    "Employees receive Rs 3000 per month for gym reimbursement.",
    "Employees can claim Rs 2000 per month for home internet.",
    "Employees have a 90 day notice period."
]

documentEmbeddings = embeddingModel.encode(documents)

def cosineSimilarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(qEmbedding):
    scores = []
    for i, doc in enumerate(documentEmbeddings):
        similarity = cosineSimilarity(qEmbedding, doc)
        scores.append((similarity, documents[i]))
    scores.sort(reverse=True)
    return scores[0]

def ask_llm(question):
    qEmbedding = embeddingModel.encode(query)
    context = retrieve(qEmbedding)[1]
    sysPrompt = f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}"""
    response = client.chat.completions.create(model=groqModel, messages=[
        {
            "role": "system",
            "content": sysPrompt
        },
        {
            "role": "user",
            "content": question
        }
    ])
    return response.choices[0].message.content
    
query = "What is my name?"
answer = ask_llm(query)
print(answer)
