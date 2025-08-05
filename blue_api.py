from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama
import faiss
import pickle
from sentence_transformers import SentenceTransformer

app = FastAPI()

# Enable CORS for web widget
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load knowledge base once at startup
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index('knowledge_base.index')
with open('chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat_with_blue(request: ChatRequest):
    try:
        # Get relevant context
        query_embedding = model.encode([request.message])
        _, indices = index.search(query_embedding.astype('float32'), 3)
        context = '\n'.join([chunks[i] for i in indices[0]])
        
        # Enhanced prompt
        enhanced_prompt = f'''Based on this knowledge about Bluestone Secondary:
{context}

Question: {request.message}'''
        
        # Get response from BlueOne
        response = ollama.generate(model='BlueOne', prompt=enhanced_prompt)
        
        return {"response": response['response']}
    except Exception as e:
        return {"response": f"I'm having trouble right now. Please try again later. Error: {str(e)}"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
