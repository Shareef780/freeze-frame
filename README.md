# FREEZE FRAME — *time moves only when you move*

A first-person arena shooter in the browser. Stand still and the world freezes: bullets hang in
the air, enemies stop mid-stride. Every step, look or shot lets time flow. Dodge, shoot, shatter
enemies into shards, throw empty guns, and watch a real-time replay of every level you clear.

**New: Claude vs GPT.** Watch two AI squads fight in *The Red Room*. Each squad has a language-model
commander that reads the battlefield every few seconds and calls a tactic (push, flank, hold cover,
focus fire) with a line of trash talk. Time freezes while the models think.

**Demo:** [Claude vs GPT gameplay](media/ClaudeVsGPT_gameplay.mp4)

Built to put five NVIDIA Deep Learning Institute courses into one game.

## How each course is used

| Course | In the game | Code |
|---|---|---|
| **Fundamentals of Deep Learning** | Enemies aim with a neural network (8→24→24→2) that predicts where you'll be 0.6 s ahead. After each level it **retrains on your own dodges** in the browser, so enemies learn your style. | `freezeframe/aim_model.py`, `scripts/train_aim.py` |
| **Transformer-Based NLP** | *Build a level*: type "6 enemies with shotguns in the warehouse, fast" and token classification tags COUNT / WEAPON / ARENA / MOD to build it. | `freezeframe/level_ner.py` (BERT fine-tuning + rule fallback) |
| **Accelerated Data Science** | Every frame is logged; the post-level heatmap, accuracy, close calls and bullet-time ratio come from it. Across runs, cuDF crunches millions of rows on the GPU. | `freezeframe/telemetry.py` |
| **Prompt Engineering** | SENSEI, the coach: persona prompt, few-shot examples, silent chain-of-thought over your stats. | `freezeframe/prompts.py` |
| **Rapid LLM App Development** | A LangChain tool-calling agent on NVIDIA NIM builds levels (`set_arena`, `add_enemies`, `add_modifier`) and writes SENSEI's debrief. | `freezeframe/agent.py`, `server.py` |

**AI vs AI commanders.** With the server running and `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` set,
the real Claude (Anthropic API, default `claude-sonnet-5-5`, override with `CLAUDE_MODEL`) and GPT
(OpenAI API, default `gpt-4o-mini`, override with `GPT_MODEL`) command their squads via `/api/commander`.
Without keys, built-in stand-ins with different styles play instead and are labelled *offline stand-in*
on screen: Claude's is careful (cover, flanks, slower but more accurate shots), GPT's is aggressive
(pushes, focus fire, faster but looser shots). Fighters' low-level aiming uses the same aim network.

**What runs where.** Offline, the browser runs the real aim network (inference + online training),
the telemetry analytics and a rule-based tagger. With the server, level building uses the LLM agent
or a fine-tuned BERT tagger, SENSEI is a live LLM, and runs are saved for cuDF analysis.

## Play
Open `web/index.html` in a browser (Three.js is bundled in `web/vendor/`).

| | Desktop | Phone |
|---|---|---|
| Move | WASD / arrows | left stick |
| Aim | mouse (click to lock) | drag right side |
| Shoot / punch | left click | FIRE |
| Throw gun | right click or Q | THROW |
| Retry | R | button |

Add `#demo` to the URL to watch the AI autopilot play.

## Run with the AI backend
```bash
pip install -r requirements.txt
export NVIDIA_API_KEY=nvapi-...        # optional: LLM agent + SENSEI via NVIDIA NIM
export ANTHROPIC_API_KEY=...  OPENAI_API_KEY=...   # optional: real Claude vs GPT commanders
uvicorn server:app                     # open http://localhost:8000
```
Optional extras:
```bash
python scripts/train_aim.py --torch    # retrain the aim net (PyTorch, GPU) and bake weights into the game
python -c "from freezeframe.level_ner import train_bert; train_bert()"   # fine-tune BERT tagger
pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12        # GPU telemetry analytics
pytest
```

## Layout
```
web/index.html          the game (single file)
web/vendor/             three.min.js for offline play
freezeframe/            aim_model · level_ner · telemetry · prompts · agent
server.py               FastAPI: game + /api/level /api/debrief /api/telemetry
scripts/train_aim.py    train aim net → weights into the game
tests/
```
