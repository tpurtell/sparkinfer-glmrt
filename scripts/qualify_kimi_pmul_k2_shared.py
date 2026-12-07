"""Exercise the linked SM120 C/AOT ABI with the official shared K2 source on real hardware."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from kimi_pmul_k2_oracle import H, I, layer, require

M_VALUES=(1,2,4,8,16,32,64,128,256,512,1024,2048,4096)


class Programs:
    def __init__(self, directory):
        self.manifest=json.loads((directory/"manifest.json").read_bytes())
        self.lib=C.CDLL(str(directory/"qualification.so"))
        self.calls={}
        self.stream=torch.cuda.current_stream()
        for e in self.manifest["programs"]:
            name=e["name"]
            get=getattr(self.lib,"load_"+name)
            get.argtypes=[];get.restype=None;get()
            f=getattr(self.lib,"run_"+name)
            f.argtypes=[C.c_void_p]*len(e["pointers"])+[C.c_int32,C.c_void_p]
            f.restype=C.c_int32
            self.calls[name]=f
        if len(self.calls)!=24:
            raise ValueError("incomplete K2 program inventory")

    def launch(self,name,args,m):
        status=self.calls[name](*(x.data_ptr() for x in args),m,torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"{name}: CUDA wrapper returned {status}")


def device_copy(values):
    return torch.from_numpy(np.array(values,order="C",copy=True)).cuda()


class Projection:
    def __init__(self,programs,name,shards,rank,weights,input_rows,capacity):
        self.programs=programs
        self.down=name=="down"
        self.k,self.n=(I//shards,H) if self.down else (H,I//shards)
        self.prefix=f"kimi_pmul1x_k2_shared_{'down' if self.down else 'gate_up'}_{'tp2' if shards==2 else 'full'}_"
        packed,channel,block,signs=weights
        self.raw=packed.chunk(shards)[rank]
        self.channel=channel.chunk(shards)[rank]
        self.block=block
        self.signs=signs
        self.x=input_rows[:,rank*self.k:(rank+1)*self.k].contiguous() if self.down else input_rows
        self.rot=torch.empty((capacity,self.k),device="cuda",dtype=torch.float16)
        self.part=torch.empty((capacity,self.n),device="cuda",dtype=torch.float32)
        self.y=torch.empty((capacity,self.n),device="cuda",dtype=torch.float32 if self.down else torch.bfloat16)
        self.live=torch.empty(1,device="cuda",dtype=torch.int32)

    def run(self,n,live=False,last=True):
        suffix="_live" if live else ""
        tail=[self.live] if live else []
        self.programs.launch(self.prefix+"ingress"+suffix,[self.x,self.channel if self.down else self.signs,self.rot,*tail],n)
        block=[] if self.down else [self.block]
        self.programs.launch(self.prefix+"core"+suffix,[self.rot,self.raw,*block,self.part,*tail],n)
        if last:
            self.egress(self.part,n,live)
        return self.y[:n]

    def egress(self,partial,n,live=False):
        tail=[self.live] if live else []
        factors=[self.block,self.signs] if self.down else [self.channel]
        self.programs.launch(self.prefix+"egress"+("_live" if live else ""),[partial,*factors,self.y,*tail],n)


def check_reference(actual,expected):
    a=actual.float().cpu().numpy().astype("f8")
    b=expected.astype("f8")
    require(a.shape == b.shape, f"oracle shape mismatch: {a.shape} vs {b.shape}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "oracle comparison contains non-finite values")
    rms=np.sqrt(np.mean(b*b,axis=1))
    require(np.all(rms > 0), "oracle reference contains a zero row")
    rel=np.sqrt(np.mean((a-b)**2,axis=1))/rms
    cos=np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    require(np.max(rel) < 0.005 and np.min(cos) > 0.99998,
            f"oracle mismatch: max relative L2={np.max(rel)}, min cosine={np.min(cos)}")
    return dict(rows=len(a),max_row_relative_l2=float(rel.max()),min_row_cosine=float(cos.min()))


def equal(x,y,label):
    typ=torch.int16 if x.element_size()==2 else torch.int32
    if not torch.equal(x.contiguous().view(typ),y.contiguous().view(typ)):
        raise RuntimeError(f"{label}: bit mismatch, max abs {(x.float()-y.float()).abs().max().item()}")


def graph_replay(proj,cap,expected):
    proj.live.fill_(cap)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        proj.run(cap,True)
    for m in (0,1,cap//2,cap-1,cap,1):
        proj.live.fill_(m)
        proj.y.fill_(float("nan"));proj.part.fill_(float("nan"));proj.rot.fill_(float("nan"))
        graph.replay()
        equal(proj.y[:m],expected[:m],f"graph replay {m}")
        for out in (proj.y,proj.part,proj.rot):
            require(torch.isnan(out[m:cap]).all().item(), f"graph replay wrote inactive rows at live count {m}")


def timing(proj,m):
    s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    proj.run(m)
    torch.cuda.synchronize()
    samples=[]
    for _ in range(5):
        s.record();proj.run(m);e.record();e.synchronize()
        samples.append(s.elapsed_time(e)*1000)
    return dict(rows=m,median_us=statistics.median(samples),samples_us=samples)


def main(args):
    require(torch.cuda.get_device_capability() == (12,0), "qualification requires an SM120 device")
    bits,data=layer(args.snapshot)
    cap=17 if args.sanitize else max(M_VALUES)
    x=device_copy(bits[:cap]).view(torch.bfloat16)
    short=17 if args.sanitize else 64
    baseline=np.load(args.oracle)
    p=Programs(args.programs)
    report=dict(source_commit=p.manifest["source_commit"],device=torch.cuda.get_device_name(),
                oracle_sha256=hashlib.sha256(args.oracle.read_bytes()).hexdigest(),
                reference="independent official layer-001 K2 units; BF16 token embedding rows, first 6144 channels for down",
                checksums=144,projections={})
    ms=(1,17) if args.sanitize else M_VALUES
    for name in ("gate","up","down"):
        weights=tuple(device_copy(v) for v in data[name])
        full=Projection(p,name,1,0,weights,x,cap)
        halves=[Projection(p,name,2,r,weights,x,cap) for r in (0,1)]
        record=dict(geometry=[],row_curve=[])
        # Compare full vs both rank-local kernels for every declared smoke/curve width.
        for m in ms:
            expected=full.run(m)
            if full.down:
                for half in halves:
                    half.run(m,last=False)
                summed=halves[0].part[:m]+halves[1].part[:m]
                equal(summed,full.part[:m],"TP2 FP32 sum")
                halves[0].egress(summed,m)
                actual=halves[0].y[:m]
            else:
                actual=torch.cat([half.run(m) for half in halves],dim=1)
            equal(expected,actual,f"{name} full vs TP2 m={m}")
            selected=np.flatnonzero(baseline["rows"]<m)
            reference=check_reference(expected[baseline["rows"][selected].tolist()],baseline[name][selected])
            record["geometry"].append(dict(rows=m,**{"oracle":reference}))
        # Eager and device-live programs must share bits at every row count.
        for pr in (full,*halves):
            fixed=pr.run(short).clone()
            for m in (range(1,short+1) if not args.sanitize else (1,7,17)):
                equal(pr.run(m),fixed[:m],f"{name} prefix {m}")
                pr.live.fill_(m)
                equal(pr.run(short,True)[:m],fixed[:m],f"{name} live prefix {m}")
            graph_replay(pr,short,fixed)
        if not args.sanitize:
            for m in ms:
                record["row_curve"].append({"full":timing(full,m),"tp2_rank":timing(halves[0],m)})
        record["bitwise_prefix_rows"]=short
        record["graph_replay"]=True
        report["projections"][name]=record
        print(name,"passed",flush=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("snapshot","oracle","programs","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--sanitize",action="store_true")
    main(parser.parse_args())
