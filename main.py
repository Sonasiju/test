import os
import uuid
import fitz
import chromadb

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
model = os.getenv("GROQ_MODEL")

db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(name="documents")


class Question(BaseModel):
    question: str


class Chat(BaseModel):
    message: str


@app.get("/")
def home():
    return {"message": "Welcome to AI Assistant"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed")

    content = await file.read()

    try:
        pdf = fitz.open(stream=content, filetype="pdf")
        text = "\n".join(page.get_text() for page in pdf)
        pdf.close()

    except Exception:
        raise HTTPException(400, "Unable to read PDF")

    if not text.strip():
        raise HTTPException(400, "No readable text found")

    collection.add(
        documents=[text],
        ids=[str(uuid.uuid4())],
        metadatas=[{"filename": file.filename}]
    )

    return {"message": "Document uploaded successfully"}


@app.post("/chat")
def chat(data: Chat):

    if not data.message.strip():
        raise HTTPException(400, "Message cannot be empty")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant."
                },
                {
                    "role": "user",
                    "content": data.message
                }
            ]
        )

        return {
            "answer": response.choices[0].message.content
        }

    except Exception:
        raise HTTPException(502, "Unable to generate response")


@app.post("/ask")
def ask(data: Question):

    if not data.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    if collection.count() == 0:
        return {"answer": "Please upload a document first"}

    results = collection.query(
        query_texts=[data.question],
        n_results=min(2, collection.count())
    )

    context = "\n".join(results["documents"][0])

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Answer only using the provided document context. If the answer is not present, say it is not mentioned in the document."
                },
                {
                    "role": "user",
                    "content": f"Context: {context}\nQuestion: {data.question}"
                }
            ]
        )

        return {
            "question": data.question,
            "answer": response.choices[0].message.content
        }

    except Exception:
        raise HTTPException(502, "Unable to generate answer")


