import csv
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ai.model import Driver

app = FastAPI(title="AI Driving Student")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "drives.csv"
LOG = ROOT / "models" / "train.log"
HEADER = ["run", "track", "s0", "s1", "s2", "s3", "s4", "action"]
job = None


class Run(BaseModel):
    track: int
    rows: list[tuple[int, int, int, int, int, int]]


class Sensors(BaseModel):
    model: Literal["epoch_0", "epoch_5", "best"]
    sensors: list[float] = Field(min_length=5, max_length=5)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(ROOT / "static" / "dashboard.html")


@app.get("/stats")
def stats():
    counts = {"rows": 0, "left": 0, "straight": 0, "right": 0}
    if DATA.exists():
        names = {"-1": "left", "0": "straight", "1": "right"}
        with DATA.open(newline="") as f:
            for row in csv.DictReader(f):
                counts["rows"] += 1
                counts[names[row["action"]]] += 1
    return counts


@app.post("/save")
def save(run: Run):
    DATA.parent.mkdir(exist_ok=True)
    new = not DATA.exists()
    run_id = int(time.time() * 1000)
    with DATA.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(HEADER)
        writer.writerows([run_id, run.track, *row] for row in run.rows)
    return stats()


@app.post("/predict")
def predict(data: Sensors):
    path = ROOT / "models" / f"{data.model}.pt"
    if not path.exists():
        raise HTTPException(404, "Train the model first")
    net = Driver()
    net.load_state_dict(torch.load(path))
    net.eval()
    with torch.no_grad():
        steer = net(torch.tensor([data.sensors]) / 150).item()
    return {"steer": steer}


@app.post("/train")
def start_training():
    global job
    if not DATA.exists():
        raise HTTPException(400, "Record data first")
    if job is None or job.poll() is not None:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("w") as f:
            job = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "ai" / "train.py")],
                stdout=f, stderr=subprocess.STDOUT,
                env={**os.environ, "MPLBACKEND": "Agg"})
    return {"started": True}


@app.get("/training", response_class=PlainTextResponse)
def training_log():
    return LOG.read_text(errors="replace") if LOG.exists() else ""


@app.get("/sample")
def sample():
    if not DATA.exists():
        return []
    with DATA.open(newline="") as f:
        return list(csv.reader(f))[:11]


@app.get("/image/{name}")
def image(name: Literal["curves", "confusion"]):
    path = ROOT / "models" / f"{name}.png"
    if not path.exists():
        raise HTTPException(404, "Train the model first")
    return FileResponse(path)