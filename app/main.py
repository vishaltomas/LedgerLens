from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from config import settings
from rag.generate import Generate
from app.schemas import AskRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.generator = Generate()
    yield
    app.state.generator.retrieval.conn.close()

app = FastAPI(title="LedgerLens", lifespan=lifespan)

@app.get("/health")
def health():
    checks={}
    # checkig DB connection
    try:
        app.state.generator.retrieval.conn.execute("SELECT 1")
        checks["database"] = "ok"
    except Exception as e:
        checks["database"] = f"error: {e}"

    # Check whether ollama server is up or down
    try:
        tags = requests.get(f"{settings.llm_base_url}/api/tags", timeout=3).json()
        available_models = [m["name"] for m in tags["models"]]
        checks["llm"] = (
            "ok" if settings.llm_model in available_models 
            else f"model {settings.llm_model} not present" 
            )
    except requests.RequestException as e:
        checks["llm"] = f"error: {e}"

    healthy = all(res == "ok" for res in checks.values())
    return JSONResponse({
        "status": "ok" if healthy else "degraded",
        **checks
    }, status_code=200 if healthy else 503)


@app.post("/ask")
async def generate(body: AskRequest):
    question = body.question
    return app.state.generator.generate(question)
