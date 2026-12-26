"""Generate public synthetic encoder and logits parity data; no dataset access.
Run with Python, NumPy and PyTorch from any working directory.
"""
import sys
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
from event_model import Multi
from export_event import payload, network_file

def main():
    torch.manual_seed(42)
    model = nn.Module()
    model.encoder = Multi("fastgraph", 12, 2, heads=3)
    model.outer = nn.Linear(12, 30)
    model.pair = nn.Parameter(torch.zeros(2, 49, 4, 25))
    model.near = nn.Parameter(torch.zeros(2, 49, 25))
    model.triple = nn.Parameter(torch.zeros(49, 125))
    model.any = nn.Parameter(torch.zeros(125))
    model.eval()
    x = torch.randn(1, 7, 98)
    on = torch.tensor([[0., 0., .125, .25, .25, .5, .75]])
    off = on + torch.tensor([[.5, .125, .25, .125, .5, .125, .25]])
    pitch = torch.tensor([[60, 64, 67, 62, 65, 69, 72]])
    with torch.no_grad():
        h = model.encoder(x, on, off, pitch, torch.ones_like(pitch, dtype=torch.bool))
        logits = model.outer(h)
    # Independent exhaustive CRF oracle (5**7 paths), including a fixed finger.
    import itertools
    paths = torch.tensor(list(itertools.product(range(5), repeat=7)))
    paths = paths[paths[:, 3] == 2]
    score = logits[0, 0, paths[:, 0]].double()
    for t in range(1, 7):
        g, f = paths[:, t-1], paths[:, t]
        score += logits[0, t, f].double() + logits[0, t, 5+5*g+f].double()
        if on[0,t] == on[0,t-1]:
            score -= 6 * (f <= g)
    # Constant-by-index but finger-dependent nonzero transition tables.
    pair = torch.arange(25, dtype=torch.float32)/100 - .12
    triple = torch.arange(125, dtype=torch.float32)/500 - .124
    for t in range(1, 7):
        score += pair[5*paths[:,t-1]+paths[:,t]].double()
        if t >= 2:
            score += triple[25*paths[:,t-2]+5*paths[:,t-1]+paths[:,t]].double()
    probability = score.softmax(0)
    marginal = torch.stack([(probability[:, None] * (paths[:,t,None] == torch.arange(5))).sum(0) for t in range(7)])
    def line(t):
        return " ".join(format(float(v), ".9g") for v in t.detach().reshape(-1)) + "\n"
    network_file(model)
    output = Path(sys.argv[1])
    with output.open("x", encoding="utf-8") as f:
        f.write(payload(model) + "".join(map(line, (x, on, off, pitch, h, logits, marginal))))

if __name__ == "__main__":
    main()
