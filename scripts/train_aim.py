"""Train the enemy aim network and bake its weights into the game.
   python scripts/train_aim.py          (NumPy)
   python scripts/train_aim.py --torch  (PyTorch, uses the GPU if present)"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeframe import aim_model as am  # noqa: E402

X, Y = am.make_dataset()
split = int(len(X) * .9)
base = float(((Y[split:]) ** 2).mean())
params = am.train_torch(X[:split], Y[:split]) if "--torch" in sys.argv else am.train(X[:split], Y[:split])
err = am.mse(params, X[split:], Y[split:])
print(f"samples {len(X)}  holdout mse {err:.4f}  (no-lead baseline {base:.4f}, {100 * (1 - err / base):.0f}% better)")

html = Path(__file__).resolve().parents[1] / "web" / "index.html"
if html.exists():
    s = html.read_text()
    s = re.sub(r"/\*AIM_WEIGHTS\*/.*?/\*END\*/", "/*AIM_WEIGHTS*/" + am.export_json(params) + "/*END*/", s, flags=re.S)
    html.write_text(s); print("weights written into", html)
