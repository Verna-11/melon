from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import openai, os
import faiss
import numpy as np

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

app = FastAPI()

# Sample documents for RAG
docs = [ "tinanong ako bakit ayaw ko daw mag bago",
        "tumatanda lang ako pero hindi ako naluluma." ]
# Generate embeddings and store in FAISS
def embed(texts):
    res = openai.embeddings.create(model="text-embedding-3-small", input=texts)
    return np.array([r.embedding for r in res.data])

doc_embeddings = embed(docs)
index = faiss.IndexFlatL2(len(doc_embeddings[0]))
index.add(doc_embeddings)

class Query(BaseModel):
    message: str

@app.post("/chat")
async def chat(q: Query):
    user_embed = embed([q.message])[0].reshape(1, -1)
    _, indices = index.search(user_embed, k=2)
    context = "\n".join(docs[i] for i in indices[0])

    system_prompt = f"""
Ikaw si Melon, isang makatang pusa na Tagalog ang gamit. Sagutin mo ang tanong base sa mga sumusunod na impormasyon:
{context}
"""

    chat = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q.message}
        ]
    )
    return {"reply": chat.choices[0].message.content}
