"""Export Fast-GraphConformer weights in the experimental EventV1 payload."""
import torch

def payload(model):
    e = model.encoder
    assert e.kind == "fastgraph" and e.local.attend is None
    width = e.inner.out_features
    heads = e.rel.place.weight.shape[1]
    def dense(m):
        return [m.weight.T, m.bias]
    def norm(m):
        return [m.weight, m.bias]
    def block(b):
        attention = ([torch.zeros(width), torch.zeros(width),
                      torch.zeros(width, 3*width), torch.zeros(3*width),
                      torch.zeros(width,width), torch.zeros(width)]
                     if b.attend is None else
                     [*norm(b.norms[0]), *dense(b.attend.enter), *dense(b.attend.leave)])
        return [*attention, *norm(b.norms[1]), *dense(b.along.enter),
                b.along.along.weight[:,0].T, b.along.along.bias,
                *norm(b.along.norm), *dense(b.along.leave),
                *norm(b.norms[2]), *dense(b.mix[0]), *dense(b.mix[3])]
    rows = [*dense(e.inner), *(getattr(e.rel,k).weight for k in ("place","interval","gap","held")),
            *block(e.local), *block(e.coarse), *dense(e.pool), *dense(e.gate),
            *norm(e.norm), *dense(model.outer)]
    assert len(rows) == 58
    assert all(torch.isfinite(r).all() for r in rows)
    return "\n".join(" ".join(format(float(v), ".9g") for v in r.detach().cpu().reshape(-1)) for r in rows)+"\n"

def network_file(model):
    """Export a complete single-network container, including CRF transitions."""
    e = model.encoder
    width = e.inner.out_features
    heads = e.rel.place.weight.shape[1]
    if e.inner.in_features != 98 or not 1 <= width <= 512 or not 1 <= heads <= 16 or width % heads:
        raise ValueError("unsupported EventV1 dimensions")
    pair = model.pair + model.near[:, :, None, :]
    triple = model.triple + model.any
    if pair.numel() != 9800 or triple.numel() != 6125:
        raise ValueError("invalid chain table dimensions")
    def line(t):
        if not torch.isfinite(t).all():
            raise ValueError("nonfinite chain weights")
        return " ".join(format(float(v), ".9g") for v in t.detach().cpu().reshape(-1))
    return (f"BEM-1-networks-v1\n1\nevent-v1 {width} {heads} 0\n"
            + payload(model) + line(pair) + "\n" + line(triple) + "\n")
