"""Shared unaligned CTA-scoped named barrier helper for warp-specialized kernels."""

from cutlass import Int32
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def sync_named_barrier(
    *,
    barrier_id: int | Int32,
    number_of_threads: int | Int32,
    loc=None,
    ip=None,
) -> None:
    """Unaligned CTA-scoped named barrier (PTX ``barrier.sync id, count``).

    ``cute.arch.barrier`` (and CUTLASS ``pipeline.NamedBarrier.wait_unaligned`` /
    ``arrive_and_wait``) lower to ``nvvm.barrier`` (``bar.sync``, implicitly
    ``.aligned``), which per PTX ISA requires every participating thread to
    execute the same textual instruction. Warp-specialized producer/consumer
    branches synchronize across distinct PCs (or pair ``barrier.arrive`` with
    ``barrier.sync``) and therefore require the unaligned ``barrier.cta.sync``
    variant (``aligned=False``).
    """
    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(number_of_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )
