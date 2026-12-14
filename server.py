"""FREEZE FRAME game server.   Run:  uvicorn server:app   then open http://localhost:8000

Serves the browser game and plugs in the Python AI modules:
  GET  /api/status      -> which backends are live
  POST /api/level       -> {"text": "..."}  -> level config (LLM agent, BERT NER, or rules)
  POST /api/debrief     -> run stats -> SENSEI coaching line (LLM with persona prompts)
  POST /api/telemetry   -> append a run's events to data/telemetry.csv (analysed with cuDF)
  POST /api/commander   -> AI vs AI: the real Claude / GPT picks its squad's next tactic
                           (needs ANTHROPIC_API_KEY and/or OPENAI_API_KEY)
The game also runs fully offline; with the server these features use the real models.
"""
import csv
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from freezeframe import agent, telemetry

app = FastAPI(title="FREEZE FRAME")
level_agent = agent.LevelAgent()
DATA = Path("data"); DATA.mkdir(exist_ok=True)


class LevelReq(BaseModel):
    text: str


class Run(BaseModel):
    run: str
    level: int
    events: list[list]       # [t_game, t_real, event, x, z]


@app.get("/api/status")
def status():
    return {"llm": agent.llm() is not None, "ner": level_agent.tagger.backend, "data": telemetry.BACKEND,
            "commanders": agent.commanders_live(), "models": {"claude": agent.CLAUDE_MODEL, "gpt": agent.GPT_MODEL}}


class Order(BaseModel):
    team: str
    round: int = 1
    score: dict = {}
    you: list = []
    enemies: list = []
    cover: list = []


@app.post("/api/commander")
def commander(o: Order):
    return agent.commander(o.team if o.team in ("claude", "gpt") else "gpt", o.model_dump())


@app.post("/api/level")
def level(req: LevelReq):
    return level_agent.build(req.text[:300])


@app.post("/api/debrief")
def debrief(stats: dict):
    return {"line": agent.debrief(stats)}


@app.post("/api/telemetry")
def save(run: Run):
    f = DATA / "telemetry.csv"; new = not f.exists()
    with f.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(telemetry.COLUMNS)
        for e in run.events[:20000]:
            w.writerow([run.run, run.level, *e])
    return {"saved": len(run.events)}


app.mount("/", StaticFiles(directory="web", html=True), name="game")
