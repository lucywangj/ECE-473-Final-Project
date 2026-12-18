"""Pretrain the four serve-network sizes on ATP serve rows (Josh's pretrain / pretrain_arch, unchanged)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from tennis_kalshi.features.build import serve_table
from tennis_kalshi.pipeline import pretrained
from tennis_kalshi.experiments.nets import pretrain_arch, save_arch, val_nll, load_arch

torch.set_num_threads(4)
rows = serve_table()
t = time.time(); prep = pretrained(rebuild=True)
h = prep.history
print(f"small: epochs {len(h)}, best val NLL {min(x['val_nll'] for x in h):.5f} (Kalman only {h[0]['kalman_only_val_nll']:.5f}), {time.time()-t:.0f}s", flush=True)
for arch in ("medium", "large", "xlarge"):
    t = time.time(); prep = pretrain_arch(rows, arch); save_arch(prep, arch); h = prep.history
    print(f"{arch}: epochs {len(h)}, best val NLL {min(x['val_nll'] for x in h):.5f} (Kalman only {h[0]['kalman_only_val_nll']:.5f}), {time.time()-t:.0f}s", flush=True)
