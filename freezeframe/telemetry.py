"""[Fundamentals of Accelerated Data Science]
Combat telemetry analytics on the GPU with RAPIDS cuDF (pandas fallback on CPU).

Each run logs one row per event: positions every frame, shots, hits, close calls, deaths.
Across thousands of runs that is millions of rows — exactly the groupby/histogram work
cuDF accelerates. The browser computes the same stats for a single run.
"""
from __future__ import annotations

import numpy as np

try:
    import cudf as xdf
    GPU = True
except ImportError:
    import pandas as xdf
    GPU = False

BACKEND = "RAPIDS cuDF (GPU)" if GPU else "pandas (CPU fallback)"
COLUMNS = ["run", "level", "t_game", "t_real", "event", "x", "z"]   # event: pos|shot|hit|close|kill|death


def load(path):
    return xdf.read_csv(path)


def synth_runs(n_runs=200, seed=0):
    """Fake telemetry for tests and benchmarks (~n_runs * 600 rows)."""
    rng = np.random.default_rng(seed); rows = []
    for r in range(n_runs):
        tr = 0.0; tg = 0.0; x = z = 0.0
        for i in range(600):
            moving = rng.random() < .55; dt = 1 / 60; tr += dt; tg += dt * (1 if moving else .05)
            if moving: x += rng.normal(0, .08); z += rng.normal(0, .08)
            ev = rng.choice(["pos", "shot", "hit", "close", "kill"], p=[.9, .04, .03, .02, .01])
            rows.append((r, 1 + r % 5, tg, tr, ev, x, z))
    return xdf.DataFrame(rows, columns=COLUMNS)


def summary(df) -> "xdf.DataFrame":
    """Per-run accuracy, close calls and bullet-time ratio."""
    ev = df.groupby(["run", "event"]).size().reset_index(name="n")
    piv = ev.pivot(index="run", columns="event", values="n").fillna(0)
    t = df.groupby("run").agg({"t_game": "max", "t_real": "max"})
    out = piv.join(t)
    out["accuracy"] = out.get("hit", 0) / out.get("shot", 1).clip(lower=1)
    out["bullet_time_x"] = out["t_real"] / out["t_game"].clip(lower=1e-3)
    return out.reset_index()


def heatmap(df, bins=48, extent=12.0):
    """2-D histogram of player positions (where players stand and dodge)."""
    pos = df[df["event"] == "pos"]
    x = pos["x"].to_numpy() if not GPU else pos["x"].values.get()
    z = pos["z"].to_numpy() if not GPU else pos["z"].values.get()
    h, _, _ = np.histogram2d(x, z, bins=bins, range=[[-extent, extent], [-extent, extent]])
    return h / max(1, h.max())


def level_difficulty(df):
    """Deaths and close calls per level: which levels to rebalance."""
    d = df[df["event"].isin(["death", "close"])]
    return d.groupby(["level", "event"]).size().reset_index(name="n").sort_values(["level", "event"])
