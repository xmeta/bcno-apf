"""Experimental event encoder reference; requires evaluation/encoder_study.py on sys.path."""
import torch
from torch import nn
import encoder_study as e

class Multi(nn.Module):
    def __init__(self,kind,width,layers,inputs=e.INPUTS,heads=8,drop=.2):
        super().__init__()
        self.kind=kind
        self.inner=nn.Linear(inputs,width)
        self.local=e.Block(width,heads,drop,kind not in ("fast","fastgraph"),e.Convolution(width,4,groups=width))
        self.coarse=e.Block(width,heads,drop,True,e.Convolution(width,2,groups=width) if kind in ("fast","fastgraph","zipconformer") else None)
        self.rel=e.Relation(heads,kind in ("graphzip","fastgraph","zipconformer"))
        self.fine=e.Relation(heads,kind in ("graphzip","fastgraph","zipconformer")) if kind not in ("fast","fastgraph") else None
        self.norm=nn.LayerNorm(width)
        self.pool=nn.Linear(width,1)
        self.gate=nn.Linear(2*width,width)
        self.factor=4 if kind in ("fast","fastgraph") else 2
    def forward(self,x,on,off,pitch,mask):
        x=torch.relu(self.inner(x))*mask[...,None]
        x=self.local(x,self.fine(on,off,pitch,mask) if self.fine else None,mask)*mask[...,None]
        b,n,d=x.shape
        start=torch.cat([torch.ones_like(mask[:,:1]),on[:,1:]!=on[:,:-1]],1)&mask
        idx=(start.long().cumsum(1)-1).clamp_min(0)
        size=int(start.sum(1).max().item())
        size=max(size,1)
        ids=idx[...,None].expand(-1,-1,d)
        weight=torch.sigmoid(self.pool(x))*mask[...,None]
        den=x.new_zeros(b,size,1).scatter_add(1,idx[...,None],weight)
        z=x.new_zeros(b,size,d).scatter_add(1,ids,x*weight)/den.clamp_min(1e-8)
        cm=den.squeeze(-1)>0
        co=on.new_full((b,size),float("inf")).scatter_reduce(1,idx,on.masked_fill(~mask,float("inf")),reduce="amin").masked_fill(~cm,0)
        cf=off.new_full((b,size),float("-inf")).scatter_reduce(1,idx,off.masked_fill(~mask,float("-inf")),reduce="amax").masked_fill(~cm,0)
        cp=pitch.new_zeros(b,size).scatter_add(1,idx,pitch*mask)
        count=idx.new_zeros(b,size).scatter_add(1,idx,mask.long()).clamp_min(1)
        cp=cp.div(count,rounding_mode="floor")
        z=self.coarse(z,self.rel(co,cf,cp,cm),cm)*cm[...,None]
        z=z.gather(1,ids)
        return self.norm(x+torch.sigmoid(self.gate(torch.cat([x,z],-1)))*z)*mask[...,None]
