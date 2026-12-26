"""Export Fast-GraphConformer weights in the experimental EventV1 payload."""
import torch

def payload(model):
    e = model.encoder
    if e.kind != "fastgraph" or e.local.attend is not None or e.coarse.attend is None:
        raise ValueError("unsupported EventV1 architecture")
    width = e.inner.out_features
    heads = e.rel.place.weight.shape[1]
    def dense(m):
        return [m.weight.T, m.bias]
    def norm(m):
        return [m.weight, m.bias]
    def block(b, radius):
        conv = b.along.along
        if (conv.in_channels, conv.out_channels, conv.groups, conv.kernel_size,
            conv.padding, conv.dilation, conv.stride) != (
                width, width, width, (2*radius+1,), (radius,), (1,), (1,)):
            raise ValueError("unsupported convolution geometry")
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
            *block(e.local, 4), *block(e.coarse, 2), *dense(e.pool), *dense(e.gate),
            *norm(e.norm), *dense(model.outer)]
    def block_shapes(radius):
        return [(width,), (width,), (width,3*width), (3*width,),
                (width,width), (width,), (width,), (width,),
                (width,2*width), (2*width,), (2*radius+1,width), (width,),
                (width,), (width,), (width,width), (width,),
                (width,), (width,), (width,2*width), (2*width,),
                (2*width,width), (width,)]
    shapes = [(98,width), (width,), (65,heads), (49,heads), (21,heads), (4,heads)]
    shapes += block_shapes(4) + block_shapes(2)
    shapes += [(width,1), (1,), (2*width,width), (width,),
               (width,), (width,), (width,30), (30,)]
    if [tuple(r.shape) for r in rows] != shapes or not all(torch.isfinite(r).all() for r in rows):
        raise ValueError("invalid encoder payload")
    return "\n".join(" ".join(format(float(v), ".9g") for v in r.detach().cpu().reshape(-1)) for r in rows)+"\n"

def network_file(model):
    """Export a complete single-network container, including CRF transitions."""
    e = model.encoder
    width = e.inner.out_features
    heads = e.rel.place.weight.shape[1]
    if e.inner.in_features != 98 or not 1 <= width <= 512 or not 1 <= heads <= 16 or width % heads:
        raise ValueError("unsupported EventV1 dimensions")
    if (tuple(model.pair.shape), tuple(model.near.shape), tuple(model.triple.shape), tuple(model.any.shape)) != ((2,49,4,25),(2,49,25),(49,125),(125,)):
        raise ValueError("invalid chain tensor shapes")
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
