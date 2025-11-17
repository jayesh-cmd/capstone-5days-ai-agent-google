# main.py
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from brain import brain

app = FastAPI(title="Shopping Agent Backend")

class ChatInput(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
async def chat_endpoint(input_data: ChatInput):
    reply = await brain(input_data.text)
    return {"agent_response": reply}