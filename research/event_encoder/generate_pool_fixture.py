from pathlib import Path
import numpy as np
import torch
torch.manual_seed(42)
cases=[]
for n,width in [(1,3),(7,5),(256,8)]:
    x=torch.randn(n,width)
    on=(torch.arange(n)//3).float()
    off=on+torch.rand(n)+.1
    pitch=torch.randint(21,109,(n,))
    w=torch.sigmoid(torch.randn(n))
    idx=torch.unique_consecutive(on,return_inverse=True)[1]
    size=int(idx.max())+1
    z=torch.zeros(size,width).scatter_add_(0,idx[:,None].expand(-1,width),x*w[:,None])
    den=torch.zeros(size).scatter_add_(0,idx,w)
    z/=den[:,None].clamp_min(1e-8)
    # The shortest decimal that reads back as the same f32 (clippy::excessive_precision).
    def floats(t):return '['+','.join(f'{np.float32(float(v))!s}f32' for v in t.flatten())+']'
    def ints(t):return '['+','.join(str(int(v)) for v in t.flatten())+']'
    cases.append(f'''    {{
        let (z, ids, _) = event_pool(&{floats(x)}, {width}, &{floats(on)}, &{floats(off)}, &{ints(pitch)}, &{floats(w)}).unwrap();
        assert_eq!(ids, {ints(idx)});
        for (a,b) in z.iter().zip({floats(z)}) {{ assert!((a-b).abs() < 2e-6); }}
    }}''')
fixture=Path("src/bem/event_pool_fixture.rs")
fixture.write_text("// Synthetic PyTorch CPU scatter_add reference, seed 42. No training data.\n#[test]\nfn torch_pool_parity() {\n"+"\n".join(cases)+"\n}\n",encoding="utf-8")
