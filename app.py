"""Loopback-only web dashboard. Run: python -m uvicorn app:app --host 127.0.0.1 --port 8000"""
from pathlib import Path
import json
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from phishbench.benchmark import demo_data,read_csv,run

ROOT=Path(__file__).resolve().parent
app=FastAPI(title="PhishBench AI",version="0.1.0")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
class Experiment(BaseModel):
    csv_text:str|None=Field(default=None,max_length=40_000_000)
    label_column:str="label"
    phishing_value:str="1"
    split:str="auto"
    holdout:str|None=None
    seed:int=Field(42,ge=0,le=2**32-1)

@app.get("/")
def index(): return FileResponse(ROOT/"static/index.html")

@app.get("/api/demo")
def demo():
    return json.loads((ROOT/"results/demo.json").read_text())

@app.post("/api/experiment")
def experiment(req:Experiment):
    try:
        synthetic=req.csv_text is None
        data=demo_data(seed=req.seed) if synthetic else read_csv(req.csv_text)
        return run(data,label_column=req.label_column,phishing_value=req.phishing_value,
                   mode=req.split,holdout=req.holdout,seed=req.seed,synthetic=synthetic,
                   dataset_name="Synthetic demonstration" if synthetic else "Uploaded feature CSV")
    except (ValueError,TypeError,KeyError) as e:
        raise HTTPException(status_code=400,detail=str(e)) from e
