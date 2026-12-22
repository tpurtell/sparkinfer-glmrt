"""GLM Flash NextN packed wk, head weights and gate must share a stable K16 fold."""

from ..conftest import require_b12x


def test_nextn_projection_keys_and_tiles():
    from b12x.integration.cuteafd import glmf

    g = glmf.GLM53_FLASH
    for rows in (64, 128):
        target = glmf._IndexProducer(g, rows)
        draft = glmf._IndexProducer(g, rows, compensated_wk=True)
        legacy_q = glmf.glm_projection(4096, 1536, wide=rows > 64)
        legacy_k = glmf.glm_projection(288, 4096)
        assert target.key() == (legacy_q.key(), legacy_k.key(), g)
        assert draft.wq.key() == target.wq.key()
        assert draft.key() != target.key()
        tiled = draft.wk.row_tiled
        assert tiled.tiled and tiled.default.kernel.compensated
        assert all(tile.kernel.compensated for tile in tiled.tiled)


def test_nextn_projection_matches_fixed_compensated_bytes():
    device = require_b12x()
    import torch

    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection
    from b12x.integration.cuteafd import glmf
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    def program(launch):
        return compile_program(
            launch, name="test_glmf_nextn_wk",
            operands=(Operand("x", torch.bfloat16, "[rows,4096]"),
                      Operand("w", torch.bfloat16, "[288,4096]"),
                      Operand("out", torch.bfloat16, "[rows,288]", "out")),
            scalars=(Scalar("rows"),), key=launch.key())

    tiled = program(glmf._IndexProducer(glmf.GLM53_FLASH, 128, compensated_wk=True).wk)
    fixed = program(TmaBf16Projection(288, 4096, tiles_by_rows=(), compensated=True))
    gen = torch.Generator(device=device).manual_seed(1080)
    w = (torch.randn((288, 4096), generator=gen, device=device) / 16).bfloat16()
    x = torch.randn((128, 4096), generator=gen, device=device).bfloat16()

    def project(prog, rows):
        out = torch.full((rows, 288), float("nan"), dtype=torch.bfloat16, device=device)
        prog.launch(x[:rows], w, out, scalars=(rows,))
        assert torch.isfinite(out).all()
        return out.view(torch.int16)

    single = project(tiled, 1)
    for rows in (1, 7, 16, 17, 63, 64, 65, 128):
        result = project(tiled, rows)
        assert torch.equal(result, project(fixed, rows)), rows
        assert torch.equal(result[:1], single), rows
