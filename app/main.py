from _frozen_importlib_external import SourcelessFileLoader
from fastapi import FastAPI
from pydantic import BaseModel
from app.rag import get_rag_chain

app = FastAPI()

rag = get_rag_chain()

class Query(BaseModel):
    question: str


@app.post("/ask")
def ask_question(query: Query):
    result = rag(query.question)
    return result

