"""[Fundamentals of Deep Learning]
Enemy aim network: an MLP that predicts where the player will be 0.6 s from now,
from the player's last 4 velocity vectors. Enemies lead their shots with it.

The browser game runs this exact network (same layer sizes, tanh activations) and
fine-tunes it online with SGD on *your* movement, so enemies learn how you dodge.

Training here uses NumPy (Adam, mini-batches) so it runs anywhere; `AimNet` is the
identical PyTorch model for GPU training on real telemetry.
"""
from __future__ import annotations

import json
import numpy as np

LAYERS = [8, 24, 24, 2]      # 4 x (vx, vz)  ->  (dx, dz) over the next 0.6 s
VEL_SCALE, DISP_SCALE = 5.0, 3.0
STEP, HORIZON = 0.15, 0.6


# ---------------- synthetic "human dodging" trajectories ----------------
def synth_trajectory(rng, n=400, dt=0.05):
    """Strafes, zig-zags, sprints, circles and stops — how players dodge bullets."""
    v = np.zeros(2); out = []; t_switch = 0; mode = "stop"; heading = rng.uniform(0, 2 * np.pi)
    for i in range(n):
        if i * dt >= t_switch:
            mode = rng.choice(["strafe", "zigzag", "sprint", "circle", "stop"], p=[.3, .25, .2, .15, .1])
            heading = rng.uniform(0, 2 * np.pi); t_switch = i * dt + rng.uniform(.4, 1.4); sign = rng.choice([-1, 1])
        speed = {"stop": 0, "strafe": 4.0, "zigzag": 4.5, "sprint": 5.0, "circle": 4.0}[mode]
        if mode == "zigzag" and (i % 10 == 0): heading += sign * np.pi * .6; sign = -sign
        if mode == "circle": heading += 2.2 * dt
        target = speed * np.array([np.cos(heading), np.sin(heading)])
        v += (target - v) * min(1, dt * 8)          # human-like acceleration
        out.append(v.copy())
    return np.array(out)


def make_dataset(n_traj=600, seed=0, dt=0.05):
    rng = np.random.default_rng(seed); X, Y = [], []
    k, h = int(STEP / dt), int(HORIZON / dt)
    for _ in range(n_traj):
        vel = synth_trajectory(rng, dt=dt); pos = np.cumsum(vel * dt, axis=0)
        for i in range(4 * k, len(vel) - h, 3):
            hist = np.concatenate([vel[i - j * k] for j in range(4)]) / VEL_SCALE
            X.append(hist); Y.append((pos[i + h] - pos[i]) / DISP_SCALE)
    return np.array(X, np.float32), np.array(Y, np.float32)


# ---------------- NumPy MLP ----------------
def init(seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(1 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)) for a, b in zip(LAYERS, LAYERS[1:])]


def forward(params, X):
    acts = [X]; h = X
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1: h = np.tanh(h)
        acts.append(h)
    return h, acts


def mse(params, X, Y):
    return float(((forward(params, X)[0] - Y) ** 2).mean())


def train(X, Y, epochs=40, lr=3e-3, batch=256, seed=0, verbose=True):
    params = init(seed); m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]; v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    rng = np.random.default_rng(seed); t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            xb, yb = X[idx[s:s + batch]], Y[idx[s:s + batch]]
            out, acts = forward(params, xb); g = 2 * (out - yb) / len(xb); t += 1
            for i in reversed(range(len(params))):
                W, b = params[i]; gW, gb = acts[i].T @ g, g.sum(0)
                if i > 0: g = (g @ W.T) * (1 - acts[i] ** 2)
                for j, (p, gp) in enumerate(((W, gW), (b, gb))):
                    m[i][j][...] = .9 * m[i][j] + .1 * gp; v[i][j][...] = .999 * v[i][j] + .001 * gp ** 2
                    p -= lr * (m[i][j] / (1 - .9 ** t)) / (np.sqrt(v[i][j] / (1 - .999 ** t)) + 1e-8)
        if verbose and ep % 10 == 0: print(f"epoch {ep:3d}  mse {mse(params, X[:4000], Y[:4000]):.4f}")
    return params


def export_json(params) -> str:
    return json.dumps({"layers": LAYERS, "W": [np.round(W, 4).tolist() for W, _ in params], "b": [np.round(b, 4).tolist() for _, b in params]}, separators=(",", ":"))


# ---------------- PyTorch twin (GPU training on real telemetry) ----------------
try:
    import torch
    import torch.nn as nn

    class AimNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 2))

        def forward(self, x):
            return self.net(x)

    def train_torch(X, Y, epochs=40, lr=3e-3):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = AimNet().to(dev); opt = torch.optim.Adam(model.parameters(), lr)
        ds = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(Y))
        for ep in range(epochs):
            for xb, yb in torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True):
                opt.zero_grad(); loss = ((model(xb.to(dev)) - yb.to(dev)) ** 2).mean(); loss.backward(); opt.step()
        layers = [l for l in model.net if isinstance(l, nn.Linear)]
        return [(l.weight.detach().cpu().numpy().T, l.bias.detach().cpu().numpy()) for l in layers]
except ImportError:
    pass
