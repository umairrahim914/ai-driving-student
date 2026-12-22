from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI(title="AI Driving Student")
STATIC = Path(__file__).resolve().parent.parent / "static"


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")
