"""CPU-only coordinator argument contracts (no CUDA/DSL imports)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/benchmark_mixed_trellis.py"
TREE = ast.parse(SOURCE.read_text())
HOST = SOURCE.parents[1] / "b12x/moe/_shared/kernels/w4a16/host.py"


def test_source_provenance_is_frozen_before_cuda_imports(tmp_path, monkeypatch):
    runner = tmp_path / "benchmarks/benchmark_mixed_trellis.py"
    runner.parent.mkdir()
    runner.write_text("runner-v1")
    replay = runner.with_name("spark_expert_replay.py")
    replay.write_text("replay-v1")
    native = runner.with_name("spark_native_replay.py")
    native.write_text("native-v1")
    package = tmp_path / "b12x"
    package.mkdir()
    first, second = package / "a.py", package / "z.py"
    first.write_text("a-v1")
    second.write_text("z-v1")
    scope = dict(Path=Path, hashlib=hashlib)
    nodes = [node for node in TREE.body
             if isinstance(node, ast.FunctionDef) and node.name == "snapshot_prefill_sources"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    snapshot = scope["snapshot_prefill_sources"]
    frozen = snapshot(tmp_path)
    entries = sorted(f"{path.relative_to(tmp_path).as_posix()}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                     for path in (runner, replay, native, first, second))
    assert frozen == (hashlib.sha256("".join(entries).encode()).hexdigest(), 5)
    monkeypatch.setattr(Path, "rglob", lambda self, pattern: iter((second, first)))
    assert snapshot(tmp_path) == frozen
    replay.write_text("replay-v2")
    assert snapshot(tmp_path) != frozen
    replay.write_text("replay-v1")
    first.write_text("a-v2")
    assert snapshot(tmp_path) != frozen
    assert frozen == (hashlib.sha256("".join(entries).encode()).hexdigest(), 5)
    startup = next(i for i, node in enumerate(TREE.body) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Tuple)
                           and any(isinstance(name, ast.Name) and name.id == "PREFILL_SOURCE_SHA256"
                                   for name in target.elts) for target in node.targets))
    imports = [i for i, node in enumerate(TREE.body)
               if (isinstance(node, ast.Import) and any(alias.name == "torch" for alias in node.names))
               or (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("b12x"))]
    assert imports and all(startup < index for index in imports)
    result = next(node for node in ast.walk(TREE) if isinstance(node, ast.keyword)
                  and node.arg == "source_sha256")
    assert isinstance(result.value, ast.Name) and result.value.id == "PREFILL_SOURCE_SHA256"


def benchmark():
    names = {"parse_coordinator_arm", "coordinator_compile_options", "coordinator_route_waves",
             "coordinator_preflight", "benchmark_parser", "parse_prefill_arm", "compact_prefill_fixture",
             "muse_route_waves", "coordinator_routes_sha256", "coordinator_output", "muse_partial_binding"}
    tables = {"GLM_CAPACITIES", "GLM_PROFILES", "GLM_ROUTES", "COORDINATOR_FAMILIES",
              "COORDINATOR_PROFILES", "SERVED_ROUTE_BLOCKS", "SERVED_TOKEN_ROTATION",
              "PREFILL_FAMILIES"}
    glm_profiles = {"rtx-tp1": 2048, "rtx-tp2": 1024, "spark-tp6-width384": 384,
                    "spark-tp6-width256": 256, "spark-tp4-width512": 512}
    glm_routes = SOURCE.parent / "fixtures/glm53_prefill_routes_realistic.json"
    scope = dict(argparse=argparse, hashlib=hashlib, json=json, Path=Path, re=re, SimpleNamespace=SimpleNamespace,
                 __file__=str(SOURCE),
                 GLM_PROFILES=glm_profiles, GLM_ROUTES=glm_routes)
    host_names = {"route_pack_capacity", "route_pack_numel_capacity", "route_pack_token_capacity",
                  "max_packed_route_slots"}
    # Exec the source's own family tables, so the contracts below run against
    # the shipped table rather than a copy that can drift from it.
    table_nodes = [n for n in TREE.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id in tables for t in n.targets)]
    exec(compile(ast.Module(body=table_nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    for tree, selected in ((ast.parse(HOST.read_text()), host_names), (TREE, names)):
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in selected]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    return SimpleNamespace(**scope)


def arguments(b, *extra):
    return b.benchmark_parser().parse_args([
        "--prefill-family", "glm", "--role", "coordinator", "--output", "result.json", *extra])


@pytest.mark.parametrize("profile,width", [("rtx-tp1", 2048), ("rtx-tp2", 1024)])
@pytest.mark.parametrize("capacity", [256, 1024, 2048, 2752, 4096])
def test_cooperative_matches_export_contract(profile, width, capacity):
    b = benchmark()
    for sms in (170, 188):
        props = SimpleNamespace(multi_processor_count=sms, shared_memory_per_block_optin=101376)
        opts = b.coordinator_compile_options(profile, capacity, {}, props)
        assert (opts["hidden_size"], opts["intermediate_size"], opts["top_k"], opts["route_num_experts"]) == (6144, width, 8, 256)
        assert opts["tier0_num_experts"] == opts["tier1_num_experts"] == 256
        assert (opts["tier0_bits"], opts["tier1_bits"]) == (4, 5)
        assert opts["sms"] == sms
        assert opts["full_rotation_output_dtype"] == "fp32"
        assert opts["moe_block_size"] == (8 if capacity == 256 else 64)
        assert opts["token_major_rotation"] == (capacity > 256)
        assert not opts["warp_specialized"] and not opts["fused_input_rotation"]
        assert opts["max_m_blocks"] >= (capacity * 8 + 256 * (opts["moe_block_size"] - 1) + opts["moe_block_size"] - 1) // opts["moe_block_size"]


def test_variant_plumbing_and_preflight():
    b = benchmark()
    args = arguments(b, "--coordinator-arm", "wire:mode=ws,wire=1,stages=3,dynamic=1,ctas=1,route_block=32,tile=64/128/64/128")
    capacities, specs, routes, waves, compact = b.coordinator_preflight(args)
    assert compact is None
    assert capacities == [256, 1024, 2048, 2752, 4096] and routes == ["random", "realistic"]
    assert len(waves) == 72 and specs[0] == ("coop", {})
    opts = b.coordinator_compile_options(args.profile, 2752, specs[1][1], SimpleNamespace(multi_processor_count=170, shared_memory_per_block_optin=101376))
    assert opts["warp_specialized"] and opts["input_format"] == "e4m3_k32"
    assert opts["force_tile_config"] == (64, 128, 64, 128)
    assert opts["moe_block_size"] == 32 and opts["force_blocks_per_sm"] == 1
    assert opts["ws_input_stages"] == 3 and opts["ws_dynamic_tiles"]
    assert not opts["token_major_rotation"] and not opts["fused_input_rotation"]


@pytest.mark.parametrize("text", ["bad", "coop:mode=ws", "a:wire=2", "a:stages=1", "a:route_block=17",
                                 "a:mode=other", "a:tile=64/256", "a:unknown=1", "a:wire=1,wire=0"])
def test_bad_arm(text):
    with pytest.raises(argparse.ArgumentTypeError):
        benchmark().parse_coordinator_arm(text)


@pytest.mark.parametrize("text", ["a:mode=ws,rotation=token", "a:mode=ws,route_block=8", "a:wire=1",
                                 "a:stages=3", "a:dynamic=1", "a:rotation=fused,route_block=8",
                                 "a:tile=64/128/64/256", "a:tile=64/192/64/256"])
def test_invalid_combinations_fail_before_hardware(text):
    b = benchmark()
    with pytest.raises(ValueError):
        b.coordinator_preflight(arguments(b, "--coordinator-arm", text))


@pytest.mark.parametrize("extra", [("--capacities", "256,80"), ("--capacities", "256,256"),
                                   ("--route-distributions", "random,bad"), ("--rounds", "0"),
                                   ("--k5-experts", "257"), ("--intermediate", "1024")])
def test_invalid_arguments(extra):
    b = benchmark()
    with pytest.raises(ValueError):
        b.coordinator_preflight(arguments(b, *extra))


@pytest.mark.parametrize("profile,width,tile", [("spark-tp6-width384", 384, (64, 192, 64, 256)),
                                               ("spark-tp6-width256", 256, (64, 256, 64, 256)),
                                               ("spark-tp4-width512", 512, (64, 256, 64, 256))])
def test_glm_spark_served_exports(profile, width, tile):
    b = benchmark()
    args = arguments(b, "--role", "spark", "--profile", profile, "--capacities", "1024,2752,4096")
    capacities, specs, _, _, compact = b.coordinator_preflight(args)
    assert compact is None
    assert specs[0] == ("coop", {}) and specs[1][0] == "served"
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    for capacity in capacities:
        opts = b.coordinator_compile_options(profile, capacity, specs[1][1], props)
        assert opts["intermediate_size"] == width and opts["force_tile_config"] == tile
        assert opts["full_rotation_output_dtype"] == "bf16" and opts["sms"] == 48
        assert opts["moe_block_size"] == 64 and opts["warp_specialized"]
        assert opts["input_format"] == "e4m3_k32" and opts["ws_input_stages"] == 3
        assert opts["ws_dynamic_tiles"] and opts["force_blocks_per_sm"] == 1


def test_spark_defaults_unchanged():
    args = benchmark().benchmark_parser().parse_args(["--prefill-family", "qwen4", "--output", "result.json"])
    assert args.role == "spark" and args.route_layer == 23
    assert args.prefill_arm == [] and args.rounds == 5 and args.replays == 100


def test_routes_filter_and_reject_malformed(tmp_path):
    b = benchmark()
    assert len(b.coordinator_route_waves(b.GLM_ROUTES, 7)) == 9
    path = tmp_path / "routes.json"
    data = dict(schema=1, model="zai-org/GLM-5.3", waves=[dict(layer=7, rows=256, expert_rows=[[e, 256] for e in range(8)])])
    path.write_text(json.dumps(data))
    assert len(b.coordinator_route_waves(path)) == 1
    data["waves"][0]["expert_rows"][0][0] = 256
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="histogram"):
        b.coordinator_route_waves(path)


@pytest.mark.parametrize("profile,width", [("rtx-tp1", 2048), ("rtx-tp2", 1024)])
@pytest.mark.parametrize("capacity", [256, 1024, 2048, 2752, 4096])
def test_glmf_cooperative_matches_export_contract(profile, width, capacity):
    b = benchmark()
    for sms in (170, 188):
        props = SimpleNamespace(multi_processor_count=sms, shared_memory_per_block_optin=101376)
        opts = b.coordinator_compile_options(profile, capacity, {}, props, "glmf")
        assert (opts["hidden_size"], opts["intermediate_size"], opts["top_k"], opts["route_num_experts"]) == (4096, width, 8, 288)
        assert opts["tier0_num_experts"] == opts["tier1_num_experts"] == 288
        assert (opts["tier0_bits"], opts["tier1_bits"]) == (3, 4)
        assert opts["swiglu_limit"] == 10.0
        assert opts["sms"] == sms
        assert opts["full_rotation_output_dtype"] == "fp32"
        assert opts["moe_block_size"] == (8 if capacity == 256 else 64)
        assert opts["token_major_rotation"] == (capacity > 256)
        assert not opts["warp_specialized"] and not opts["fused_input_rotation"]
        assert opts["max_m_blocks"] >= (capacity * 8 + 288 * (opts["moe_block_size"] - 1) + opts["moe_block_size"] - 1) // opts["moe_block_size"]


def test_glmf_preflight_and_foreign_fixture_refusal():
    b = benchmark()
    args = b.benchmark_parser().parse_args([
        "--prefill-family", "glmf", "--role", "coordinator", "--route-distributions", "random",
        "--k5-experts", "72", "--output", "result.json",
        "--coordinator-arm", "wire:mode=ws,wire=1,stages=3,dynamic=1,ctas=1,route_block=32,tile=64/128/64/128",
    ])
    capacities, specs, routes, waves, compact = b.coordinator_preflight(args)
    assert compact is None
    assert capacities == [256, 1024, 2048, 2752, 4096] and routes == ["random"] and waves == []
    opts = b.coordinator_compile_options(args.profile, 2752, specs[1][1],
                                         SimpleNamespace(multi_processor_count=188, shared_memory_per_block_optin=101376), "glmf")
    assert opts["hidden_size"] == 4096 and opts["route_num_experts"] == 288
    assert (opts["tier0_bits"], opts["tier1_bits"]) == (3, 4) and opts["swiglu_limit"] == 10.0
    assert opts["warp_specialized"] and opts["input_format"] == "e4m3_k32"
    assert opts["force_tile_config"] == (64, 128, 64, 128) and opts["moe_block_size"] == 32
    with pytest.raises(ValueError, match="no realistic route fixture"):
        b.coordinator_preflight(b.benchmark_parser().parse_args([
            "--prefill-family", "glmf", "--role", "coordinator", "--output", "result.json"]))
    with pytest.raises(ValueError, match="zai-org/GLM-5.3-Flash"):
        b.coordinator_route_waves(b.GLM_ROUTES, family="glmf")
    with pytest.raises(ValueError, match="zai-org/GLM-5.3-Flash"):
        b.coordinator_preflight(b.benchmark_parser().parse_args([
            "--prefill-family", "glmf", "--role", "coordinator", "--route-distributions", "random",
            "--routes", str(b.GLM_ROUTES), "--output", "result.json"]))
    with pytest.raises(ValueError):
        b.coordinator_preflight(b.benchmark_parser().parse_args([
            "--prefill-family", "glmf", "--role", "spark", "--profile", "spark-tp6-width512",
            "--route-distributions", "random", "--output", "result.json"]))
    with pytest.raises(ValueError):
        b.coordinator_preflight(b.benchmark_parser().parse_args([
            "--prefill-family", "glmf", "--role", "coordinator", "--route-distributions", "random",
            "--k5-experts", "289", "--output", "result.json"]))


# Shipped cooperative coordinator policy per family: (capacity, block, token).
SERVED = {
    ("qwen4", 256): (32, False), ("qwen4", 1024): (32, True), ("qwen4", 4096): (32, True),
    ("v41", 256): (8, False), ("v41", 1024): (8, False), ("v41", 4096): (8, False),
    ("dsv4p", 256): (8, False), ("dsv4p", 1024): (64, True), ("dsv4p", 2752): (64, True),
    ("kimik3", 256): (8, False), ("kimik3", 1024): (64, True), ("kimik3", 4096): (8, False),
    ("kimik3", 2048): (8, False), ("kimik3", 2752): (8, False),
}


FAMILY_PROFILE = {"qwen4": "rtx-tp1", "v41": "rtx-tp2", "dsv4p": "rtx-tp2", "kimik3": "rtx-tp2"}


@pytest.mark.parametrize("family,capacity", sorted(SERVED))
def test_family_served_defaults_match_exporter(family, capacity):
    b = benchmark()
    block, token = SERVED[(family, capacity)]
    options = b.coordinator_compile_options(FAMILY_PROFILE[family], capacity, {}, SimpleNamespace(
        multi_processor_count=188, shared_memory_per_block_optin=101376), family)
    assert options["moe_block_size"] == block
    assert options["token_major_rotation"] == token
    assert not options["warp_specialized"]
    assert options["full_rotation_output_dtype"] == "fp32"


@pytest.mark.parametrize("family,profile,capacity,width", [
    ("qwen4", "rtx-tp1", 4096, 640), ("qwen4", "rtx-tp2-rank0", 2752, 384),
    ("qwen4", "rtx-tp2-rank1", 1024, 256), ("v41", "rtx-tp1", 4096, 2304),
    ("v41", "rtx-tp2", 1024, 1152), ("dsv4p", "rtx-tp1", 4096, 3072),
    ("dsv4p", "rtx-tp2", 2752, 1536), ("kimik3", "rtx-tp1", 1024, 3072),
    ("kimik3", "rtx-tp2", 4096, 1536)])
def test_family_compact_ws_arm_plumbing(family, profile, capacity, width):
    b = benchmark()
    args = b.benchmark_parser().parse_args([
        "--prefill-family", family, "--role", "coordinator", "--profile", profile,
        "--capacities", str(capacity), "--route-distributions", "random",
        "--output", "result.json",
        "--coordinator-arm", "s14:mode=ws,route_block=64,dynamic=1,tile=64/128/64/256"])
    capacities, specs, routes, waves, compact = b.coordinator_preflight(args)
    assert capacities == [capacity] and specs[1][0] == "s14" and compact is None
    options = b.coordinator_compile_options(profile, capacity, specs[1][1], SimpleNamespace(
        multi_processor_count=188, shared_memory_per_block_optin=101376), family)
    assert options["intermediate_size"] == width and options["hidden_size"] == b.COORDINATOR_FAMILIES[family]["hidden"]
    assert options["warp_specialized"] and options["force_tile_config"] == (64, 128, 64, 256)
    assert options["ws_dynamic_tiles"] and options["input_format"] == "bf16"
    assert options["activation"] == b.COORDINATOR_FAMILIES[family]["activation"]
    assert not options["token_major_rotation"]


FAMILY_CAPACITIES = {"qwen4": [256, 1024, 2048, 2752, 4096], "v41": [256, 1024, 2048, 2752, 4096],
                     "dsv4p": [256, 1024, 2048, 2752, 4096], "kimik3": [256, 1024, 2048, 2752, 4096]}


@pytest.mark.parametrize("family", sorted(FAMILY_CAPACITIES))
def test_family_capacity_contract(family):
    b = benchmark()
    args = b.benchmark_parser().parse_args([
        "--prefill-family", family, "--role", "coordinator", "--profile", FAMILY_PROFILE[family],
        "--route-distributions", "random", "--output", "result.json"])
    capacities, _, _, _, _ = b.coordinator_preflight(args)
    assert capacities == FAMILY_CAPACITIES[family]
    with pytest.raises(ValueError, match="no measured export"):
        b.coordinator_preflight(b.benchmark_parser().parse_args([
            "--prefill-family", family, "--role", "coordinator", "--profile", FAMILY_PROFILE[family],
            "--capacities", "2049",
            "--route-distributions", "random", "--output", "result.json"]))


@pytest.mark.parametrize("family", sorted(FAMILY_CAPACITIES))
@pytest.mark.parametrize("capacity", [2048, 2752])
def test_adaptive_capacities_and_exhaustive_preflight(family, capacity):
    b = benchmark()
    args = b.benchmark_parser().parse_args([
        "--prefill-family", family, "--role", "coordinator", "--profile", FAMILY_PROFILE[family],
        "--capacities", str(capacity), "--prefill-exhaustive",
        "--route-distributions", "random", "--output", "result.json"])
    capacities, _, _, _, _ = b.coordinator_preflight(args)
    assert capacities == [capacity]


def test_control_name_is_reserved():
    with pytest.raises(argparse.ArgumentTypeError):
        benchmark().parse_coordinator_arm("coop_control:mode=ws")


def test_n192_ws_requires_whole_projection_tiles():
    b = benchmark()
    props = SimpleNamespace(multi_processor_count=188, shared_memory_per_block_optin=101376)
    options = b.coordinator_compile_options("rtx-tp2", 2048,
        dict(mode="ws", tile=(64, 192, 64, 256)), props, "v41")
    assert options["force_tile_config"] == (64, 192, 64, 256)
    with pytest.raises(ValueError):
        b.coordinator_compile_options("rtx-tp2-rank1", 2048,
            dict(mode="ws", tile=(64, 192, 64, 256)), props, "qwen4")


def test_prefill_capacity_controls_allocation():
    b = benchmark()
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "prefill_compile_options"]
    tables = [n for n in TREE.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id in ("PREFILL_TIER_COUNTS", "PREFILL_SWIGLU_LIMITS")
                      for t in n.targets)]
    scope = dict(vars(b))
    exec(compile(ast.Module(body=tables + nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    for capacity in (1024, 2048, 2752, 4096):
        options = scope["prefill_compile_options"]("glm", 384, 64, "ws+t384", props,
                                                  compact=True, capacity=capacity)
        assert options["size_m"] == capacity
        slots = b.route_pack_capacity(capacity * 8, 64, 256, topk=8)[1]
        assert options["max_m_blocks"] == (slots + 63) // 64


@pytest.mark.parametrize("family,profile,width", [
    ("glm", "spark-compact-width384", 384), ("glm", "spark-compact-width768", 768),
    ("glmf", "spark-compact-width384", 384), ("glmf", "spark-compact-width768", 768),
    ("qwen4", "spark-compact-width384", 384), ("qwen4", "spark-compact-width256", 256),
    ("v41", "spark-compact-width640", 640),
    ("dsv4p", "spark-tp4-width768", 768), ("kimik3", "spark-tp6-width512", 512),
])
def test_spark_tuning_profile_options(family, profile, width):
    b = benchmark()
    compact = "compact" in profile
    options = b.coordinator_compile_options(profile, 2048,
        dict(mode="ws", route_block=64, dynamic=1, tile=(64, 128, 64, 256)),
        SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376),
        family, compact=compact)
    assert options["size_m"] == 2048 and options["intermediate_size"] == width
    assert options["compact_weights"] == compact
    assert options["full_rotation_output_dtype"] == "bf16"
    if compact and width >= 384:
        options = b.coordinator_compile_options(profile, 2752,
            dict(mode="ws", tile=(64, 192, 64, 256)),
            SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376),
            family, compact=True)
        assert options["force_tile_config"] == (64, 192, 64, 256)


@pytest.mark.parametrize("family,width,block,token", [
    ("glm", 384, 64, True), ("glmf", 768, 64, True),
    ("qwen4", 384, 32, True), ("qwen4", 256, 32, True),
    ("v41", 640, 8, False),
])
@pytest.mark.parametrize("capacity", [2048, 2752])
def test_compact_cooperative_matches_family_export(family, width, block, token, capacity):
    b = benchmark()
    options = b.coordinator_compile_options(f"spark-compact-width{width}", capacity, {},
        SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376),
        family, compact=True)
    assert options["moe_block_size"] == block
    assert options["token_major_rotation"] is token
    assert options["compact_weights"] and not options["warp_specialized"]
    assert options["force_tile_config"] == (64, 128, 64, 128)
    assert options["full_rotation_output_dtype"] == "bf16"
    slots = b.route_pack_capacity(capacity * options["top_k"], block,
        options["route_num_experts"], topk=options["top_k"])[1]
    assert options["max_m_blocks"] == (slots + block - 1) // block


@pytest.mark.parametrize("family,widths", [
    ("glm", {256, 384, 512, 640, 768, 1024}),
    ("glmf", {256, 384, 512, 640, 768, 1024}),
    ("qwen4", {128, 256, 384, 640}),
    ("v41", {384, 512, 640, 768, 1152}),
    ("dsv4p", {512, 768, 1024, 1536}),
    ("kimik3", {512}),
])
def test_served_spark_width_coverage(family, widths):
    b = benchmark()
    profiles = b.COORDINATOR_FAMILIES[family]["profiles"]
    served = {width for profile, width in profiles.items()
              if profile.startswith("spark-") and "compact" not in profile
              and (family != "kimik3" or profile == "spark-tp6-width512")}
    assert served == widths
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    for profile, width in profiles.items():
        if not profile.startswith("spark-") or "compact" in profile:
            continue
        for capacity in (2048, 2752):
            options = b.coordinator_compile_options(profile, capacity, {}, props, family)
            assert options["intermediate_size"] == width
            assert options["full_rotation_output_dtype"] == "bf16"
            assert options["moe_block_size"] == (8 if family in ("v41", "kimik3")
                                                else 32 if family == "qwen4" else 64)


def test_ws_oracle_prerotate_and_revision_arms():
    b = benchmark()
    args = arguments(b, "--no-coop", "--live-rows", "2048,1024,17",
                     "--coordinator-arm", "hoist:mode=ws,route_block=64,dynamic=1,prerotate=1",
                     "--coordinator-arm", "intile:mode=ws,route_block=64,dynamic=1,prerotate=0",
                     "--coordinator-arm", "parent:mode=ws,route_block=64,dynamic=1,revision=561a0889",
                     "--capacities", "2752")
    capacities, specs, _, _, _ = b.coordinator_preflight(args)
    assert [name for name, _ in specs] == ["hoist", "intile", "parent"]
    assert args.live_rows == [2048, 1024, 17] and specs[2][1]["revision"] == "561a0889"
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    hoist = b.coordinator_compile_options(args.profile, 2752, specs[0][1], props)
    intile = b.coordinator_compile_options(args.profile, 2752, specs[1][1], props)
    parent = b.coordinator_compile_options(args.profile, 2752, specs[2][1], props)
    assert hoist["ws_prerotate"] is True and intile["ws_prerotate"] is False
    # Unset keeps the kernel default and stays callable on revisions without the option.
    assert "ws_prerotate" not in parent and "revision" not in parent


@pytest.mark.parametrize("extra", [
    ["--no-coop", "--coordinator-arm", "a:mode=ws"],
    ["--no-coop", "--coordinator-arm", "a:mode=cooperative", "--coordinator-arm", "b:mode=ws"],
    ["--coordinator-arm", "a:mode=ws", "--live-rows", "300", "--capacities", "256"],
    ["--coordinator-arm", "a:mode=ws", "--live-rows", "0", "--capacities", "256"],
])
def test_ws_oracle_rejects_bad_requests(extra):
    b = benchmark()
    with pytest.raises(ValueError):
        b.coordinator_preflight(arguments(b, *extra))


@pytest.mark.parametrize("text", ["a:prerotate=2", "a:revision=HEAD", "a:revision=12ab"])
def test_bad_audit_arm(text):
    with pytest.raises(argparse.ArgumentTypeError):
        benchmark().parse_coordinator_arm(text)


@pytest.mark.parametrize("family,hidden,experts,topk,widths,clamp", [
    ("muse", 4096, 256, 8, {4096, 2048, 1024, 896, 768, 640, 512}, None),
    ("step5", 4096, 352, 8, {1536, 768, 512, 384, 256}, 7.0),
    ("ml4", 6144, 128, 4, {6144, 3072, 1280, 1152, 1024, 896, 768}, None),
])
def test_new_family_launchable_cells(family, hidden, experts, topk, widths, clamp):
    b = benchmark()
    spec = b.COORDINATOR_FAMILIES[family]
    assert set(spec["profiles"].values()) == widths
    assert len(spec["profiles"]) == len(widths)
    assert spec["capacities"] == (256, 1024, 2048, 2752, 4096)
    for profile, width in spec["profiles"].items():
        for capacity in spec["capacities"]:
            props = SimpleNamespace(multi_processor_count=48 if profile.startswith("spark-") else 170,
                                    shared_memory_per_block_optin=101376)
            opts = b.coordinator_compile_options(profile, capacity, {"mode": "ws"}, props, family)
            assert (opts["hidden_size"], opts["route_num_experts"], opts["top_k"]) == (hidden, experts, topk)
            assert opts["intermediate_size"] == width and opts["swiglu_limit"] == clamp
            assert opts["activation"] == ("silu_post_clamp" if family == "step5" else "silu")
            assert (opts["tier0_bits"], opts["tier1_bits"]) == ((4, 6) if family == "step5" else (4, 5))
    args = b.benchmark_parser().parse_args([
        "--prefill-family", family, "--role", "coordinator", "--route-distributions", "random",
        "--output", "result.json", "--coordinator-arm", "current:mode=ws"])
    assert b.coordinator_preflight(args)[3] == []


@pytest.mark.parametrize("profile", ["rtx-tp1", "spark-tp3-width512"])
def test_step_k6_tail_uses_existing_high_tier_selector(profile):
    b = benchmark()
    args = b.benchmark_parser().parse_args([
        "--prefill-family", "step5", "--role", "spark" if profile.startswith("spark-") else "coordinator",
        "--profile", profile, "--bits", "4", "6", "--k5-experts", "352",
        "--route-distributions", "random", "--layers", "3", "--output", "result.json",
        "--no-coop", "--coordinator-arm", "current:mode=ws", "--coordinator-arm", "candidate:mode=ws,dynamic=1"])
    capacities, specs, _, _, _ = b.coordinator_preflight(args)
    assert args.k5_experts == b.COORDINATOR_FAMILIES["step5"]["experts"]
    assert args.layers == 3
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    for capacity in capacities:
        for _, arm in specs:
            options = b.coordinator_compile_options(profile, capacity, arm, props, "step5", bits=args.bits)
            assert (options["tier0_bits"], options["tier1_bits"]) == (4, 6)


def muse_fixture(tmp_path, ids=None):
    import struct
    layer = tmp_path / "layer013"
    layer.mkdir(exist_ok=True)
    ids = list(range(8)) * 2 if ids is None else ids
    payloads = {"a00.ids": struct.pack("<" + "h" * len(ids), *ids),
                "a00.weights": struct.pack("<" + "f" * len(ids), *([0.125] * len(ids)))}
    for name, value in payloads.items():
        (layer / (name + ".bin")).write_bytes(value)
    data = dict(schema="cuteafd.muse.routes/1", layer=13, experts=256, top_k=8,
                ids_dtype="<i2", weights_dtype="<f4",
                files={name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()})
    index = layer / "index.json"
    index.write_text(json.dumps(data))
    return index


def test_muse_routes_histogram_and_checksums(tmp_path):
    b = benchmark()
    index = muse_fixture(tmp_path)
    waves = b.coordinator_route_waves(tmp_path, 13, "muse")
    assert waves == [dict(layer=13, rows=2, content="a00", expert_rows=[(e, 2) for e in range(8)])]
    assert b.coordinator_route_waves(index, family="muse") == waves
    digest = b.coordinator_routes_sha256(tmp_path)
    assert len(digest) == 64
    assert b.coordinator_routes_sha256(index) == hashlib.sha256(index.read_bytes()).hexdigest()
    (index.parent / "a00.ids.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        b.coordinator_route_waves(tmp_path, family="muse")


@pytest.mark.parametrize("ids,match", [(list(range(7)), "payload size"),
    ([0] * 8, "distinct"), (list(range(7)) + [256], "outside")])
def test_muse_routes_reject_bad_ids(tmp_path, ids, match):
    b = benchmark()
    muse_fixture(tmp_path, ids)
    with pytest.raises(ValueError, match=match):
        b.coordinator_route_waves(tmp_path, family="muse")


def test_muse_routes_reject_metadata_and_empty_selection(tmp_path):
    b = benchmark()
    index = muse_fixture(tmp_path)
    with pytest.raises(ValueError, match="no selected waves"):
        b.coordinator_route_waves(tmp_path, 12, "muse")
    data = json.loads(index.read_text())
    data["ids_dtype"] = ">i2"
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="little-endian"):
        b.coordinator_route_waves(tmp_path, family="muse")


@pytest.mark.parametrize("family", ["glm", "qwen4", "kimik3"])
def test_generic_output_accessor_and_metadata_unchanged(family, tmp_path):
    b = benchmark()
    # Identity preserves the generic tensor's storage, dtype and bytes; no Muse allocation/copy.
    output = bytes(range(256))
    workspace = SimpleNamespace(output=output, partial_output=b"not a summed output")
    assert b.coordinator_output(workspace, family) is output
    assert b.coordinator_output(workspace, "muse") is workspace.partial_output
    result = next(node for node in ast.walk(TREE) if isinstance(node, ast.keyword) and node.arg == "conditions"
                  and "partial_program" in ast.unparse(node.value))
    conditions = eval(compile(ast.Expression(result.value), str(SOURCE), "eval"),
                      dict(partial_program=None, compact=None, args=SimpleNamespace(prefill_family=family)))
    expected = ("synthetic projection-major weights; role-native sums (RTX FP32, Spark BF16); "
                "common E4M3/UE8M0 K32-roundtripped BF16 input; "
                "histogram replay preserves rescaled expert counts, not original token co-occurrence; "
                "warm CUDA graphs, core+top-k sum only, routing and wire preparation excluded; "
                "median of interleaved round medians, microseconds per layer")
    assert conditions.encode() == expected.encode()
    path = tmp_path / "routes.json"
    path.write_bytes(b'{"fixture":"unchanged"}\n')
    assert b.coordinator_routes_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    run = next(node for node in ast.walk(TREE) if isinstance(node, ast.FunctionDef) and node.name == "run"
               and any(isinstance(n, ast.Name) and n.id == "partial_program" for n in ast.walk(node)))
    returned = run.body[-1].value
    assert isinstance(returned, ast.IfExp) and ast.unparse(returned.orelse) == "result"


def test_muse_callback_uses_unweighted_partial_abi(monkeypatch):
    import sys
    from unittest.mock import Mock

    b = benchmark()
    namespace = b.muse_partial_binding.__globals__
    row_map = SimpleNamespace(data_ptr=lambda: 11)
    partial_output = SimpleNamespace(data_ptr=lambda: 22)
    torch = SimpleNamespace(empty=Mock(return_value=partial_output), arange=Mock(return_value=row_map),
                            bfloat16="bf16", int32="i32")
    monkeypatch.setitem(namespace, "torch", torch)
    monkeypatch.setitem(namespace, "replace", lambda obj, **kw: SimpleNamespace(**(vars(obj) | kw)))
    cute = SimpleNamespace(AddressSpace=SimpleNamespace(gmem="gmem"))
    cutlass = SimpleNamespace(Uint32="u32", BFloat16="bf16", cute=cute)
    make_ptr = Mock(side_effect=lambda dtype, address, space, assumed_align: (dtype, address, assumed_align))
    monkeypatch.setitem(sys.modules, "cutlass", cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute)
    monkeypatch.setitem(sys.modules, "b12x._lib.utils", SimpleNamespace(make_ptr=make_ptr))
    summed = Mock()
    launch = SimpleNamespace(size_m=256, top_k=8, hidden_size=4096,
                             topk_sum=SimpleNamespace(compiled=summed))
    binding = SimpleNamespace(launch=launch, device="cuda:0")
    workspace = SimpleNamespace(output=b"sum-buffer")
    program = SimpleNamespace(compiled=Mock())
    bound = b.muse_partial_binding(binding, workspace, program)
    callback = bound.launch.topk_sum.compiled
    callback("fc2", "ignored-sum", "ignored-weights", "ids", "map", "svh", 256, 256, 17, "stream")
    program.compiled.assert_called_once_with("fc2", "svh", "ids", "map", ("u32", 11, 4),
                                             ("bf16", 22, 16), 17, 17, 256, 256, "stream")
    summed.assert_not_called()
    assert binding.launch is launch and launch.topk_sum.compiled is summed
    assert workspace.output == b"sum-buffer" and workspace.partial_output is partial_output
    torch.empty.assert_called_once_with((256, 8, 4096), dtype="bf16", device="cuda:0")
    assert any(cell.cell_contents is row_map for cell in callback.__closure__)


def test_prerotate_requires_bf16_ws():
    b = benchmark()
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    for arm in ({"mode": "cooperative", "prerotate": 0}, {"mode": "ws", "wire": 1, "prerotate": 1}):
        with pytest.raises(ValueError):
            b.coordinator_compile_options("rtx-tp2", 2752, arm, props)


def oracle_helpers():
    torch = pytest.importorskip("torch")
    names = {"decode_mcg_matrix", "oracle_error", "oracle_error_no_worse",
             "coordinator_f32_oracle", "coordinator_oracle_case"}
    scope = dict(torch=torch, hashlib=hashlib)
    nodes = [node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("shape", [(16, 16), (32, 48)])
def test_oracle_decoder_matches_independent_native_reference(bits, shape):
    import numpy as np
    scope = oracle_helpers()
    torch = scope["torch"]
    reference_path = SOURCE.parents[1] / "tests/moe/test_fused_moe_trellis.py"
    tree = ast.parse(reference_path.read_text())
    names = {"_decode_mcg_fp16", "_decode_lane", "_reconstruct_native"}
    reference = dict(np=np, torch=torch, _MCG=np.uint64(0xCBAC1FED),
                     _MCG_MASK=np.uint32(0x8FFF8FFF), _MCG_OR=np.uint32(0x3B603B60))
    exec(compile(ast.Module(body=[node for node in tree.body
                                 if isinstance(node, ast.FunctionDef) and node.name in names],
                            type_ignores=[]), str(reference_path), "exec"), reference)
    rows, columns = shape
    payload = torch.randint(-(1 << 31), (1 << 31) - 1, (rows // 16, columns // 16, 8 * bits),
                            dtype=torch.int32, generator=torch.Generator().manual_seed(41 + bits))
    expected = reference["_reconstruct_native"](payload.view(torch.int16)).float()
    assert torch.equal(scope["decode_mcg_matrix"](payload.flatten(), rows, columns, bits), expected)


@pytest.mark.parametrize("error,accepted", [
    ({"max_abs": 0.9, "rms": 0.4}, True),
    ({"max_abs": 1.0, "rms": 0.5}, True),
    ({"max_abs": 1.00000001, "rms": 0.4}, False),
    ({"max_abs": 0.9, "rms": 0.50000001}, False),
    ({"max_abs": float("nan"), "rms": 0.0}, False),
])
def test_oracle_requires_both_error_metrics_without_slack(error, accepted):
    scope = oracle_helpers()
    assert scope["oracle_error_no_worse"](error, {"max_abs": 1.0, "rms": 0.5}) is accepted


@pytest.mark.parametrize("family", ["step5", "ml4"])
@pytest.mark.parametrize("tier_bits", [(4, 4), (4, 6)])
def test_f32_oracle_projection_descriptors_scales_rotations_and_clamp(family, tier_bits):
    scope = oracle_helpers()
    torch = scope["torch"]
    scope["COORDINATOR_FAMILIES"] = {family: dict(hidden=128, experts=3, swiglu_limit=7.0)}
    generator = torch.Generator().manual_seed(12)
    tiers = []
    for bits in tier_bits:
        words = 8 * 8 * 8 * bits
        tiers.append(SimpleNamespace(
            num_experts=3, intermediate_size=128, trellis_bits=bits,
            w13=torch.randint(-(1 << 31), (1 << 31) - 1, (3 * words,), generator=generator, dtype=torch.int32),
            w2=torch.randint(-(1 << 31), (1 << 31) - 1, (2 * words,), generator=generator, dtype=torch.int32),
            w13_global_scale=torch.tensor([0.8, 1.2, 1.1]), w2_global_scale=torch.tensor([1.3, 0.9])))
    descriptors = torch.tensor([[0, 512, 1, -1, -1, -1], [512, 0, 513, -1, -1, -1],
                                [0, 512, 1, -1, -1, -1]], dtype=torch.int32)
    rotations = SimpleNamespace(**{name: 0.8 + torch.rand(shape, generator=generator) * 0.4
        for name, shape in (("intermediate", (6, 384)), ("gate_suh", (6, 128)),
                            ("up_suh", (6, 128)), ("down_svh", (6, 128)))})
    mapping = torch.tensor([2, 0, 1], dtype=torch.int32)
    source = torch.randn((4, 128), generator=generator) * 4
    ids = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]], dtype=torch.int32)
    weights = torch.tensor([[0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.9, 0.1]])
    native_decode = scope["decode_mcg_matrix"]
    decoded_bits = []
    def tracked_decode(payload, rows, columns, bits):
        decoded_bits.append(bits)
        assert payload.numel() == rows // 16 * (columns // 16) * 8 * bits
        return native_decode(payload, rows, columns, bits)
    scope["decode_mcg_matrix"] = tracked_decode
    actual = scope["coordinator_f32_oracle"]((*tiers, mapping, descriptors.flatten(), rotations),
                                            source, ids, weights, family)
    assert set(decoded_bits) == set(tier_bits)
    # Independent scalar-route math with a parity-constructed normalized H128,
    # in float64 so the reference carries no F32 rounding of its own.
    f64 = torch.float64
    h = torch.tensor([[(-1.0) ** ((i & j).bit_count()) for j in range(128)] for i in range(128)],
                     dtype=f64) / 128 ** 0.5
    expected = torch.zeros(actual.shape, dtype=f64)
    clamped = False
    for row in range(4):
        for slot in range(2):
            combined = int(mapping[ids[row, slot]])
            matrices = []
            for projection in range(3):
                code = int(descriptors[projection, combined])
                tier, local = code >> 9, code & 511
                t = tiers[tier]
                words = 8 * 8 * 8 * t.trellis_bits
                offset = (local + ([2, 1][tier] if projection == 1 else 0)) * words
                payload = t.w13[offset:offset + words] if projection < 2 else t.w2[local * words:(local + 1) * words]
                scale = t.w13_global_scale[local] if projection < 2 else t.w2_global_scale[local]
                matrices.append(native_decode(payload, 128, 128, t.trellis_bits).to(f64) * scale.to(f64))
            scales = rotations.intermediate[combined].to(f64).split(128)
            x = source[row].to(f64)
            gate = (((x * rotations.gate_suh[combined].to(f64)) @ h) @ matrices[0]) @ h * scales[0]
            up = (((x * rotations.up_suh[combined].to(f64)) @ h) @ matrices[1]) @ h * scales[1]
            active = gate * torch.sigmoid(gate)
            if family == "step5":
                clamped |= bool((active > 7).any() or (up.abs() > 7).any())
                active, up = active.clamp(max=7), up.clamp(-7, 7)
            down = ((((active * up * scales[2]) @ h) @ matrices[2]) @ h) * rotations.down_svh[combined].to(f64)
            expected[row] += down * weights[row, slot].to(f64)
    assert family != "step5" or clamped
    # The oracle is F32. Its rounding scales with the output magnitude, which
    # reaches ~1.6e5 for the unclamped ML4 arm (F32 error vs float64 ~0.1 there),
    # and its GEMM order differs by BLAS backend (x86 vs aarch64). Bound the error
    # relative to the largest output: ~80 F32 ulps of it, far below any wiring
    # mistake (wrong tier, scale, rotation or clamp moves outputs by O(max)).
    torch.testing.assert_close(actual.to(f64), expected, rtol=0.0,
                               atol=1.0e-5 * float(expected.abs().max()))


@pytest.mark.parametrize("defect", [None, "rows", "graph", "determinism", "oracle"])
def test_arm_qualification_does_not_require_control_equality(monkeypatch, defect):
    import contextlib
    import statistics
    import sys
    import types
    from unittest.mock import patch
    scope = oracle_helpers()
    torch = scope["torch"]
    noise_module = types.ModuleType("benchmarks.benchmark_exlr8_a16")
    noise_module.k4_noise_summary = lambda values, control: {"seen": sorted(values)}
    runtime_module = types.ModuleType("b12x._lib.runtime_control")
    runtime_module.kernel_resolution_guard = lambda label: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, noise_module.__name__, noise_module)
    monkeypatch.setitem(sys.modules, runtime_module.__name__, runtime_module)
    source = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    ids, weights = torch.zeros((8, 1), dtype=torch.int32), torch.ones((8, 1))
    graph_active = False
    class Graph:
        def __init__(self, fn): self.fn = fn
        def replay(self):
            nonlocal graph_active
            graph_active = True
            try: self.fn()
            finally: graph_active = False
    scope.update(statistics=statistics, patch=patch, _capture=lambda fn, warmup: Graph(fn),
                 _times=lambda graph, replays: [1.0], route_pack_capacity=lambda *a, **kw: (1, 8),
                 COORDINATOR_FAMILIES={"step5": {"experts": 3}},
                 coordinator_f32_oracle=lambda *a: source.clone())
    states, modules, calls = {}, {}, {}
    for name in ("control", "candidate"):
        workspace = SimpleNamespace(output=torch.empty_like(source), fc1=torch.empty_like(source),
                                    activated=torch.empty_like(source), packed_route_indices=ids,
                                    block_expert_ids=ids, packed_route_count=ids)
        states[name] = workspace, [SimpleNamespace(launch=SimpleNamespace(moe_block_size=32))]
        modules[name] = SimpleNamespace(pack_topk_routes_by_expert=None)
        calls[name] = 0
    def run(name, rows=None, start=0):
        rows = 8 if rows is None else rows
        calls[name] += 1
        value = source[start:start + rows] + (0.25 if name == "control" else 0.125)
        if name == "candidate":
            if (defect == "rows" and (rows != 8 or start)) or (defect == "graph" and graph_active):
                value = value + 0.01
            if defect == "determinism": value = value + (calls[name] % 2) * 0.01
            if defect == "oracle": value = value + 1
        states[name][0].output[:rows].copy_(value)
        return states[name][0].output[:rows]
    args = SimpleNamespace(prefill_family="step5", prefill_exhaustive=False, live_rows=[3],
                           warmup=0, correctness_only=False, rounds=2, replays=1)
    result = scope["coordinator_oracle_case"](args, [("control", {}), ("candidate", {})], states,
        modules, run, source, ids, weights, None, 0, 8, torch.int32)
    assert result["arm_checks"]["control"]["qualified"]
    candidate = result["arm_checks"]["candidate"]
    assert not candidate["control_bitwise"]
    assert candidate["qualified"] is (defect is None)
    assert bool(result["samples_us"]["candidate"]) is (defect is None)
    assert bool(candidate["oracle_regions"])
    assert torch.equal(source, torch.arange(32, dtype=torch.float32).reshape(8, 4))


@pytest.mark.parametrize("rows,expected", [(2048, 252010496), (2752, 338523648),
                                         (4096, 503685120), (5504, 676711424)])
def test_exl3_ws_segment_formula_without_cuda(rows, expected):
    names = {"max_packed_route_slots", "exl3_ws_segment_scratch_regions",
             "exl3_ws_segment_scratch_bytes"}
    tree = ast.parse(HOST.read_text())
    scope = {}
    exec(compile(ast.Module(body=[node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[]),
        str(HOST), "exec"), scope)
    geometry = dict(rows=rows, maximum=8192, hidden=6144, intermediate=512, topk=8,
                    experts=256, block=64, max_m_blocks=1276, sms=48)
    regions = scope["exl3_ws_segment_scratch_regions"](**geometry)
    assert next(iter(regions)) == "block_expert_ids"
    assert regions["block_expert_ids"] == 4 * 1276
    # The compiled-maximum route-pack plan's table, at every live row count.
    assert regions["packed_route_indices"] == 4 * (8192 * 8 + 256 * 63)
    assert regions["rotation_gate"] == rows * 8 * 6144 * 2
    assert scope["exl3_ws_segment_scratch_bytes"](**geometry) == expected
    with pytest.raises(ValueError, match="extent"):
        scope["exl3_ws_segment_scratch_bytes"](**{**geometry, "rows": 8193})
    with pytest.raises(ValueError, match="too small"):
        scope["exl3_ws_segment_scratch_bytes"](**{**geometry, "max_m_blocks": 1})


def test_exl3_ws_row_curve_arguments():
    args = benchmark().benchmark_parser().parse_args([
        "--row-address-curve", "--prefill-family", "glm", "--profile", "spark-tp4-width512",
        "--capacity", "8192", "--rows", "2048,2752,4096,5504", "--routes", str(SOURCE.parent /
        "fixtures/glm53_prefill_routes_realistic.json"), "--compare-routes-exact", "--check-prefix-rows"])
    assert args.row_address_curve and args.capacity == 8192
    assert args.compare_routes_exact and args.check_prefix_rows


def test_ordinary_ws_fc1_lowering_is_independent_of_row_address_code():
    """Row-address merged waves must not change ordinary WS programs (v52b
    audit: #342's absolute-address FC1 cursor recompiled every in-tile-rotation
    and wire core). Every use of the row-address input base, and every Int64
    FC1 row cursor, sits under a compile-time branch on ``self.row_addresses``."""
    source = (HOST.parent / "mixed_trellis_ws.py").read_text()
    tree = ast.parse(source)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def guarded(node):
        while node in parents:
            node = parents[node]
            test = getattr(node, "test", None)
            if isinstance(node, (ast.If, ast.IfExp)) and test is not None and "row_addresses" in ast.unparse(test):
                return True
        return False

    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_ws_input_row_base")
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "_ws_input_row_base"]
    assert calls and all(guarded(call) for call in calls), "ordinary WS FC1 reads the row-address base"
    # The FC1 row cursor and its sentinels are Int64 only for row-address programs.
    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp) and "Int64" in ast.unparse(node.body) and "is_fc1" in ast.unparse(node.test):
            assert "row_addresses" in ast.unparse(node.test), ast.unparse(node)
    # The ordinary A-issue and wire-issue paths keep base + row * stride addressing.
    issue_wire = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_ws_issue_a_wire")
    text = ast.unparse(issue_wire)
    assert "Int64(row_id) * Int64(self.ws_wire_row)" in text and "get_ptr_as_int64(a_src, src)" in text
    assert method is not None


def test_spark_replay_native_library_ignores_ambient_environment(tmp_path, monkeypatch):
    from unittest.mock import Mock

    source = SOURCE.with_name("spark_expert_replay.py")
    tree = ast.parse(source.read_text())
    node, = [node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "ReplayLibraries"]
    cdll = Mock(return_value=object())
    scope = dict(c=SimpleNamespace(CDLL=cdll), hashlib=hashlib, Path=Path)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    candidate = tmp_path / "candidate"
    library = candidate / "lib/libcuteafd_native.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"candidate")
    sealed = tmp_path / "sealed.so"
    sealed.write_bytes(b"sealed")
    monkeypatch.setenv("CUTEAFD_NATIVE_LIB", str(sealed))
    args = benchmark().benchmark_parser().parse_args([
        "--spark-replay", "fixture.json", "--aot-root", str(candidate)])
    loaded = scope["ReplayLibraries"](args.aot_root, args.replay_native_library)
    digest = hashlib.sha256(b"candidate").hexdigest()
    assert loaded.native(expected=digest) is loaded.native()
    cdll.assert_called_once_with(str(library.resolve()))
    assert loaded.receipt() == [{"path": str(library.resolve()), "sha256": digest}]
    with pytest.raises(ValueError, match="replay library digest mismatch"):
        loaded.native(expected="wrong")
    overridden = scope["ReplayLibraries"](args.aot_root, sealed)
    overridden.native()
    assert cdll.call_args.args == (str(sealed.resolve()),)
    assert overridden.receipt() == [{"path": str(sealed.resolve()),
                                      "sha256": hashlib.sha256(b"sealed").hexdigest()}]
    empty = scope["ReplayLibraries"](tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        empty.native()
