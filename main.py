from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from agent import call_agent

app = FastAPI(title="SHL Assessment Recommender")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # Validate roles
    for m in messages:
        if m["role"] not in ("user", "assistant"):
            raise HTTPException(status_code=400, detail=f"Invalid role: {m['role']}")

    result = call_agent(messages)
    return ChatResponse(**result)