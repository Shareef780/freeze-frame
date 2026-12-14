"""[Rapid Application Development with LLMs]
LangChain tool-calling agent on NVIDIA NIM that:
  * builds levels from free text by calling level tools (falls back to the NER tagger), and
  * writes SENSEI's post-level coaching from telemetry stats (falls back to templates).
"""
from __future__ import annotations

import os

from . import prompts
from .level_ner import LevelTagger

MODEL = os.getenv("FREEZEFRAME_MODEL", "meta/llama-3.1-70b-instruct")


def llm():
    if not os.getenv("NVIDIA_API_KEY"):
        return None
    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        return ChatNVIDIA(model=MODEL, temperature=0.5)
    except ImportError:
        return None


class LevelAgent:
    def __init__(self):
        self.model = llm(); self.tagger = LevelTagger()

    def build(self, text: str) -> dict:
        if self.model is None:
            return {**self.tagger.level(text), "source": self.tagger.backend}
        from langchain_core.tools import tool
        cfg = {"count": 0, "weapons": [], "arena": "pillars", "mods": []}

        @tool
        def set_arena(kind: str) -> str:
            """Choose the arena layout: pillars, warehouse, corridor or rooftop."""
            cfg["arena"] = kind if kind in ("pillars", "warehouse", "corridor", "rooftop") else "pillars"; return "ok"

        @tool
        def add_enemies(count: int, weapon: str) -> str:
            """Add `count` enemies carrying `weapon` (pistol, shotgun or melee)."""
            cfg["count"] += max(0, int(count)); cfg["weapons"] += [weapon] * max(1, int(count)); return "ok"

        @tool
        def add_modifier(mod: str) -> str:
            """Add a modifier: fast, slow, dark or boss."""
            cfg["mods"].append(mod); return "ok"

        tools = {t.name: t for t in (set_arena, add_enemies, add_modifier)}
        msg = self.model.bind_tools(list(tools.values())).invoke([("system", prompts.LEVEL_AGENT_SYSTEM), ("user", text)])
        for call in getattr(msg, "tool_calls", []) or []:
            if call["name"] in tools: tools[call["name"]].invoke(call["args"])
        if cfg["count"] == 0:
            return {**self.tagger.level(text), "source": "NER fallback"}
        cfg["count"] = min(12, cfg["count"]); cfg["weapons"] = sorted(set(cfg["weapons"])) or ["pistol"]
        return {**cfg, "source": f"LLM agent ({MODEL})"}


def debrief(stats: dict) -> str:
    model = llm()
    line = prompts.DEBRIEF_TEMPLATE.format(**{"accuracy": 0, "close_calls": 0, "bullet_time_x": 1, "died": "no", **stats})
    if model is None:
        acc = stats.get("accuracy", 0)
        if acc >= .9: return f"{acc:.0%} accuracy. Your stillness speaks louder than your gun."
        return f"Only {acc:.0%} of your shots found a mark. Move to aim, not to panic."
    msgs = [("system", prompts.SENSEI_SYSTEM)] + [(m["role"], m["content"]) for m in prompts.FEW_SHOT] + [("user", line)]
    return model.invoke(msgs).content.strip()


# ---------------- AI vs AI: Claude vs GPT commanders ----------------
import json as _json
import random as _random

TACTICS = ["push", "flank_left", "flank_right", "hold_cover", "retreat", "focus"]
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
GPT_MODEL = os.getenv("GPT_MODEL", "gpt-4o-mini")


def commanders_live() -> dict:
    return {"claude": bool(os.getenv("ANTHROPIC_API_KEY")), "gpt": bool(os.getenv("OPENAI_API_KEY"))}


def _parse(text: str) -> dict:
    text = text[text.find("{"): text.rfind("}") + 1]
    d = _json.loads(text)
    if d.get("tactic") not in TACTICS:
        d["tactic"] = "push"
    if not isinstance(d.get("target"), int):
        d["target"] = None
    d["line"] = str(d.get("line", ""))[:90]
    return d


def fallback_commander(team: str, state: dict) -> dict:
    """Offline stand-in (same policy as the browser): Claude careful, GPT aggressive."""
    diff = len(state.get("you", [])) - len(state.get("enemies", []))
    if team == "claude":
        tactic = "hold_cover" if diff < 0 else "push" if diff > 0 else _random.choice(["flank_left", "flank_right", "focus"])
    else:
        tactic = _random.choice(["push", "focus"]) if diff >= 0 else _random.choice(["flank_right", "hold_cover"])
    target = state["enemies"][0]["id"] if state.get("enemies") else None
    return {"tactic": tactic, "target": target, "line": "Stand-in commander online.", "source": "offline stand-in"}


def commander(team: str, state: dict) -> dict:
    """Ask the real Claude (Anthropic API) or GPT (OpenAI API) for the squad's next tactic."""
    user = _json.dumps(state)
    try:
        if team == "claude" and os.getenv("ANTHROPIC_API_KEY"):
            import anthropic
            msg = anthropic.Anthropic().messages.create(model=CLAUDE_MODEL, max_tokens=150, system=prompts.COMMANDER_SYSTEM,
                                                        messages=[{"role": "user", "content": user}])
            return {**_parse(msg.content[0].text), "source": CLAUDE_MODEL}
        if team == "gpt" and os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            r = OpenAI().chat.completions.create(model=GPT_MODEL, max_tokens=150, response_format={"type": "json_object"},
                                                 messages=[{"role": "system", "content": prompts.COMMANDER_SYSTEM}, {"role": "user", "content": user}])
            return {**_parse(r.choices[0].message.content), "source": GPT_MODEL}
    except Exception as e:  # network, quota or parse errors: keep the match going
        return {**fallback_commander(team, state), "error": type(e).__name__}
    return fallback_commander(team, state)
