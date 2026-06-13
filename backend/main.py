from fastapi import FastAPI
from backend.router import router

app = FastAPI(
    title="Cat Dog Classifier API",
    version="1.0"
)

app.include_router(router)

@app.get("/")
def home():
    return {"message": "API is running"}