"""Independent CPU qualifier for real official layer-001 shared K2 weights."""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

REVISION = "84b2e312cd722750104c1730ec89d468ef56760b"
CODEBOOK = "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16"
H, I, UNIT = 7168, 6144, 128
GSS = np.array(0x1eee, dtype="<u2").view("<f2").astype("f4")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Safe:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            size = struct.unpack("<Q",f.read(8))[0]
            self.header = json.loads(f.read(size))
        self.base = size + 8

    def tensor(self, name, dtype, shape, count=None):
        record = self.header[name]
        require(record["dtype"] == dtype and tuple(record["shape"]) == tuple(shape),
                f"{name}: expected {dtype} {shape}, got {record}")
        types = {"U8":"u1","I8":"i1","U64":"<u8","I64":"<i8","BF16":"<u2","F16":"<f2"}
        lo, hi = record["data_offsets"]
        require(hi-lo == np.prod(shape)*np.dtype(types[dtype]).itemsize, f"{name}: invalid tensor extent")
        if count is None:
            count = shape[0]
        require(0 < count <= shape[0], f"{name}: invalid requested row count {count}")
        return np.memmap(self.path, dtype=types[dtype], mode="r", offset=self.base+lo,
                         shape=(count,*shape[1:]))


def had(x):
    """Normalized natural-order Sylvester transform."""
    out = np.array(x,dtype=np.float32,order="C",copy=True)
    require(out.shape[-1] % 128 == 0, f"H128 requires a multiple of 128 channels, got {out.shape}")
    for span in (1,2,4,8,16,32,64):
        view = out.reshape(-1,2,span)
        left,right = view[:,0].copy(),view[:,1].copy()
        view[:,0] = left+right
        view[:,1] = left-right
    return out/np.sqrt(np.float32(128))


def decode(packed,down):
    """Read bits MSB-first in LE words, with 20-bit cyclic windows ending every 4 bits."""
    words = packed.view("<u4").reshape(-1,16)
    bits = ((words[:,:,None] >> np.arange(31,-1,-1,dtype="u4")) & 1).reshape(-1,512)
    end = np.arange(1,129)*4-1
    state = bits[:,end].copy()
    for shift in range(1,20):
        state |= bits[:,(end-shift)%512]<<shift
    a,b = state*np.uint32(0x13755ec1),state*np.uint32(0xf8d9b559)
    def byte(x,s):
        return ((x>>s)&255).astype("i4")
    even = byte(a,0)+byte(a,8)+byte(b,16)+byte(b,24)-510
    odd = byte(b,0)+byte(b,8)+byte(a,16)+byte(a,24)-510
    p = np.arange(128)
    r,c = 2*((p//4)%4)+8*(p%2), p//16+8*((p//2)%2)
    tiles = np.empty((words.shape[0],16,16),dtype="f4")
    tiles[:,r,c]=even.astype("f4")*GSS
    tiles[:,r+1,c]=odd.astype("f4")*GSS
    if down:
        return tiles.reshape(H//128,8,8,16,16).transpose(1,3,0,2,4).reshape(128,H)
    return tiles.reshape(H//16,8,16,16).transpose(0,2,1,3).reshape(H,128)


def layer(snapshot):
    require(snapshot.name == REVISION, f"expected official snapshot {REVISION}, got {snapshot.name}")
    payload = Safe(snapshot/"experts/exlr8-layer-001.k2.safetensors")
    index = Safe(snapshot/"experts/exlr8-layer-001.index.safetensors")
    for src in (index,payload):
        meta = src.header["__metadata__"]
        require(meta["codebook"] == CODEBOOK and meta["layer"] == "1", f"{src.path}: wrong codebook or layer")
        require(meta["gate_up_order"] == "grouped" and meta["down_order"] == "item128",
                f"{src.path}: unsupported shared tile order")
        require(int(meta["shared_hidden_size"]) == H and int(meta["shared_intermediate_size"]) == I,
                f"{src.path}: incorrect shared projection dimensions")
    table = index.tensor("shared.k2.index","I64",(1,3,48,2))[0]
    checksums = index.tensor("shared.k2.checksum","U64",(1,3,48))[0]
    lib = ctypes.util.find_library("xxhash")
    if lib is None:
        raise RuntimeError("libxxhash is required to verify shared K2 checksums")
    xxh = ctypes.CDLL(lib).XXH64
    xxh.argtypes = (ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint64)
    xxh.restype = ctypes.c_uint64
    data = {}
    for p,projection in enumerate(("gate","up","down")):
        down = projection=="down"
        key = "shared.trellis."+projection+".pmul1x-f16"
        raw = payload.tensor(key,"U8",(I*H//4,))
        first = payload.base+payload.header[key]["data_offsets"][0]
        base = "shared.k2."+projection+"."
        ch = index.tensor(base+("suh" if down else "svh"),"F16",(1,I))[0]
        block = index.tensor(base+("sv_block" if down else "su_block"),"F16",(1,H//128))[0]
        signs = index.tensor("shared.signs."+("out" if down else "in"),"I8",(H,))
        require(np.isfinite(ch).all() and np.isfinite(block).all() and set(np.unique(signs)) == {-1,1},
                f"{projection}: invalid checkpoint scales or signs")
        for u,(offset,size) in enumerate(table[p]):
            require(offset == first+u*H*UNIT//4 and size == H*UNIT//4,
                    f"{projection} unit {u}: incorrect absolute offset or payload size")
            logical = raw[u*size:(u+1)*size].tobytes()+ch[u*UNIT:(u+1)*UNIT].tobytes()+block.tobytes()
            require(xxh(logical,len(logical),0) == checksums[p,u], f"{projection} unit {u}: XXH64 mismatch")
        data[projection]=(raw,ch,block,signs)
    embed = Safe(snapshot/"dense/exlr8-vocab.safetensors")
    inputs = embed.tensor("embed_tokens.bf16","BF16",(163840,H),4096)
    return inputs,data


def reference(snapshot,output):
    rows = np.unique([*range(64), 64,126,127,255,511,1023,2047,3071,4095])
    bits,data = layer(snapshot)
    x=(np.asarray(bits[rows],dtype="u4")<<16).view("f4")
    result={"rows":rows}
    for p,(raw,ch,block,signs) in data.items():
        print("Real K2 reference",p,flush=True)
        down=p=="down"
        source=x[:,:I] if down else x
        if down:
            rotated=had(source*ch.astype("f4"))
            y=np.zeros((len(rows),H),dtype="f4")
        else:
            rotated=had(source*signs.astype("f4"))*np.repeat(block.astype("f4"),128)
            y=np.empty((len(rows),I),dtype="f4")
        for u in range(48):
            unit=slice(128*u,128*(u+1))
            w=decode(raw[u*H*32:(u+1)*H*32],down)
            if down:
                y+=rotated[:,unit]@w
            else:
                y[:,unit]=had(rotated@w)*ch[unit].astype("f4")
        result[p] = had(y)*np.repeat(block.astype("f4"),128)*signs if down else y
        require(np.isfinite(result[p]).all() and (np.linalg.norm(result[p],axis=1)>0).all(),
                f"{p}: non-finite or zero reference row")
    np.savez(output, **result)
    print(json.dumps({"snapshot":snapshot.name,"source_rows":len(rows),"unit_checksums":144,
                      "oracle_sha256":hashlib.sha256(output.read_bytes()).hexdigest()}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path);parser.add_argument("output",type=Path)
    a=parser.parse_args();reference(a.snapshot,a.output)
