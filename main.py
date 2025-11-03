from fastapi import FastAPI
from pydantic import BaseModel
from transformers import MarianMTModel, MarianTokenizer, pipeline
import os

app = FastAPI()

# Load translation model
translation_model_name = "Helsinki-NLP/opus-mt-rw-en"
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
translation_model = MarianMTModel.from_pretrained(translation_model_name)

# Load reasoning model
reasoning_pipeline = pipeline("text-generation", model="distilgpt2", device=-1)

class InputText(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "Mbaza AI backend is running."}

@app.get("/translate")
def translate(text: str):
    tokens = translation_tokenizer.prepare_seq2seq_batch([text], return_tensors="pt")
    translated = translation_model.generate(**tokens)
    output = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
    return {"translated": output}

@app.get("/ask")
def ask(text: str):
    response = reasoning_pipeline(text, max_length=200)[0]["generated_text"]
    return {"response": response}
