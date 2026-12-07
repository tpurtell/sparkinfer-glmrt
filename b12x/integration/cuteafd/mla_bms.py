"""Direct AOT programs for open MLA pages and post-commit sealing."""

import torch

from b12x.attention._shared.kv_int_quant import mla_record_layout
from b12x.attention._shared.mla.bms import MlaBmsOpenWrite, MlaBmsSeal
from ._common import Operand, Scalar, compile_program


def compile_mla_bms_seal_aot(rope_fmt: str | None = "bf16"):
    kernel = MlaBmsSeal(mla_record_layout("i4m", rope_fmt))
    return compile_program(
        kernel, name="mla_bms_seal",
        operands=(Operand("staging", torch.bfloat16, "[staging_slots,64,512]"),
                  Operand("cache", torch.uint8, f"[pages,{kernel.stride}]", "inout"),
                  Operand("source_slots", torch.int32, "[count]", align=4),
                  Operand("page_ids", torch.int32, "[count]", align=4)),
        scalars=(Scalar("staging_slot_stride", "int64", "BF16 elements between source slots"),
                 Scalar("count")), key=("sealkv_i4_v1", rope_fmt),
        geometry={"page_rows": 64, "page_stride_bytes": kernel.stride, "rope_fmt": rope_fmt},
    )


def compile_mla_bms_open_write_aot(rope_fmt: str | None = "bf16"):
    """Each launch may fill one open page per staging slot (including partial pages)."""
    kernel = MlaBmsOpenWrite(mla_record_layout("i4m", rope_fmt))
    return compile_program(
        kernel, name="mla_bms_open_write",
        operands=(Operand("latent", torch.bfloat16, "[rows,512]"),
                  Operand("rope", torch.bfloat16, "[rows,64]", note="unused for NoPE"),
                  Operand("cache", torch.uint8, f"[pages,{kernel.stride}]", "inout"),
                  Operand("staging", torch.bfloat16, "[staging_slots,64,512]", "inout"),
                  Operand("physical_slots", torch.int64, "[rows]", align=8),
                  Operand("staging_slots", torch.int32, "[rows]", align=4)),
        scalars=(Scalar("staging_slot_stride", "int64", "BF16 elements between staging slots"),
                 Scalar("rows")), key=("sealkv_i4_v1", rope_fmt),
        geometry={"page_rows": 64, "page_stride_bytes": kernel.stride, "rope_fmt": rope_fmt},
    )
