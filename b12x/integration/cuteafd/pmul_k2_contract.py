"""Direct Kimi EXLR8-v4 K2 shared projections, ABI version 1 (CUDA-free)."""
from dataclasses import dataclass
from itertools import product

from .pmul_contract import OperandSpec

HIDDEN = 7168
INTERMEDIATE = 6144
UNIT = 128
TILE_BYTES = 64
MAX_ROWS = 4096
MAX_LIVE_ROWS = 64


@dataclass(frozen=True)
class SharedK2:
    projection: str
    tp: int
    stage: str
    live: bool = False

    def __post_init__(self):
        if (self.projection not in ("gate_up", "down") or self.tp not in (1, 2)
                or self.stage not in ("ingress", "core", "egress") or type(self.live) is not bool):
            raise ValueError(f"unsupported Kimi K2 shared specialization {self!r}")

    @property
    def down(self):
        return self.projection == "down"

    @property
    def shape(self):
        width = INTERMEDIATE // self.tp
        return (width, HIDDEN) if self.down else (HIDDEN, width)

    @property
    def name(self):
        shard = "full" if self.tp == 1 else "tp2"
        return f"kimi_pmul1x_k2_shared_{self.projection}_{shard}_{self.stage}" + ("_live" if self.live else "")

    @property
    def operands(self):
        k, n = self.shape
        def read(name, dtype, shape):
            return OperandSpec(name, dtype, shape)
        def write(name, dtype, shape):
            return OperandSpec(name, dtype, shape, role="out")
        rotated = f"[rows,{k}]"
        projected = f"[rows,{n}]"
        if self.stage == "ingress":
            factor = read("suh", "float16", f"[{k}]") if self.down else read("signs_in", "int8", f"[{k}]")
            ops = [read("x", "bfloat16", rotated), factor, write("rot", "float16", rotated)]
        elif self.stage == "core":
            ops = [read("rot", "float16", rotated), read("packed", "uint8", f"[{k*n//4}]")]
            if not self.down:
                ops.append(read("su_block", "float16", f"[{k//UNIT}]"))
            ops.append(write("partial", "float32", projected))
        elif self.down:
            ops = [read("summed", "float32", projected), read("sv_block", "float16", f"[{n//UNIT}]"),
                   read("signs_out", "int8", f"[{n}]"), write("y", "float32", projected)]
        else:
            ops = [read("partial", "float32", projected), read("svh", "float16", f"[{n}]"),
                   write("y", "bfloat16", projected)]
        if self.live:
            ops.append(OperandSpec("d_live_rows", "int32", "[1]", align=4))
        return tuple(ops)

    def geometry(self):
        k, n = self.shape
        return dict(abi_version=1, sm=120, role="coordinator", projection=self.projection, tp=self.tp,
                    stage=self.stage, device_live=self.live, k=k, n=n, tile_bytes=TILE_BYTES,
                    max_rows=MAX_LIVE_ROWS if self.live else MAX_ROWS)

    def workspace_bytes(self, rows):
        limit = self.geometry()["max_rows"]
        if type(rows) is not int or not 1 <= rows <= limit:
            raise ValueError(f"expected capacity 1..{limit}, got {rows!r}")
        k, n = self.shape
        return {"rot": 2 * rows * k, "partial": 4 * rows * n}


def inventory():
    return tuple(SharedK2(*args) for args in product(("gate_up", "down"), (1, 2),
                                                      ("ingress", "core", "egress"), (False, True)))
