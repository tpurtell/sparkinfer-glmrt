"""Compile-cache rooting: the highest-risk mechanical edit of the restructure.

Wrong fingerprint root ⇒ silent stale disk-cache hits (running old kernels),
so these assertions are load-bearing.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

compiler = importlib.import_module("b12x._lib.compiler")


def test_package_root_is_the_b12x_package():
    root = compiler._PACKAGE_ROOT
    assert root.name == "b12x", root
    assert (root / "_lib" / "compiler.py").is_file()


def test_fingerprint_tracks_source_edits(tmp_path, monkeypatch):
    (tmp_path / "kernel.py").write_text("x = 1\n")
    pycache = tmp_path / "__pycache__"
    pycache.mkdir()
    monkeypatch.setattr(compiler, "_PACKAGE_ROOT", tmp_path)

    before = compiler._compute_b12x_package_fingerprint()

    (pycache / "kernel.cpython-312.pyc").write_bytes(b"ignored")
    assert compiler._compute_b12x_package_fingerprint() == before, (
        "__pycache__ must not affect the fingerprint"
    )

    (tmp_path / "kernel.py").write_text("x = 2\n")
    after = compiler._compute_b12x_package_fingerprint()
    assert after != before, "editing any source must change the fingerprint"


def test_cache_dir_resolution_order(monkeypatch):
    for name in ("B12X_COMPILE_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)

    assert compiler._cute_compile_cache_dir() == (
        Path.home() / ".cache" / "b12x" / "compile"
    )

    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert compiler._cute_compile_cache_dir() == Path("/xdg/b12x/compile")

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", "/explicit")
    assert compiler._cute_compile_cache_dir() == Path("/explicit")


def test_disk_cache_key_includes_device_uuid_and_forwards_ordinal(monkeypatch):
    compile_callable = object()
    seen = {"calls": 0}

    def _fake_device_uuid_key(ordinal):
        seen["calls"] += 1
        seen["ordinal"] = ordinal
        return ("device_uuid", "gpu-3")

    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 3)
    monkeypatch.setattr(compiler, "_device_uuid_key", _fake_device_uuid_key)
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: (
            "package",
            "toolchain",
            (),
            (),
        ),
    )

    payload = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_cache_key_includes_device_uuid_and_forwards_ordinal,
        (),
        {},
    )
    repeated_payload = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_cache_key_includes_device_uuid_and_forwards_ordinal,
        (),
        {},
    )

    assert payload[0] == "b12x_cute_compile_cache_v3"
    assert payload[4] == ("device_uuid", "gpu-3")
    assert repeated_payload == payload
    assert seen["ordinal"] == 3
    assert seen["calls"] == 1


def test_device_uuid_key_retries_after_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(compiler, "_DEVICE_UUID_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert compiler._device_uuid_key() is None
    assert compiler._DEVICE_UUID_KEYS == {}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
    )
    expected = (
        "device_uuid",
        "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    )
    assert compiler._device_uuid_key() == expected
    assert {0: expected} == compiler._DEVICE_UUID_KEYS


def test_device_uuid_key_is_memoized_per_ordinal(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(compiler, "_DEVICE_UUID_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    boards = {0: "gpu-zero", 1: "gpu-one"}
    probes = {0: 0, 1: 0}
    current = {"index": 0}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current["index"])

    def _properties(device):
        probes[device] += 1
        return SimpleNamespace(uuid=boards[device])

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        _properties,
    )

    assert compiler._device_uuid_key() == ("device_uuid", "gpu-zero")
    current["index"] = 1
    assert compiler._device_uuid_key() == ("device_uuid", "gpu-one")
    assert compiler._device_uuid_key(0) == ("device_uuid", "gpu-zero")
    assert compiler._DEVICE_UUID_KEYS == {
        0: ("device_uuid", "gpu-zero"),
        1: ("device_uuid", "gpu-one"),
    }
    assert probes == {0: 1, 1: 1}
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: (_ for _ in ()).throw(AssertionError("cached UUID was re-probed")),
    )
    assert compiler._device_uuid_key(0) == ("device_uuid", "gpu-zero")


def test_disk_payload_retries_uuid_probe_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(compiler, "_DEVICE_UUID_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: ("package", "toolchain", (), ()),
    )
    attempts = {"count": 0}

    def _properties(_device):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient CUDA probe failure")
        return SimpleNamespace(uuid="gpu-zero")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _properties)
    compile_callable = object()

    first = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_payload_retries_uuid_probe_failure,
        (),
        {},
    )
    second = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_payload_retries_uuid_probe_failure,
        (),
        {},
    )
    third = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_payload_retries_uuid_probe_failure,
        (),
        {},
    )

    assert first[4] is None
    assert second[4] == ("device_uuid", "gpu-zero")
    assert third == second
    assert attempts["count"] == 2


def test_explicit_cache_payload_includes_device_uuid(monkeypatch):
    compile_callable = object()
    device_uuid = ("device_uuid", "gpu-seven")
    compile_options = ("--opt-level=2",)
    compile_environment = (("CUTE_DSL_ARCH", "sm_120"),)
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 7)
    monkeypatch.setattr(
        compiler,
        "_device_uuid_key",
        lambda ordinal: device_uuid if ordinal == 7 else None,
    )
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: (
            "a" * 64,
            (("python", "cpython", (3, 12, 0)),),
            compile_options,
            compile_environment,
        ),
    )
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.uuid.cache",
        1,
        ("rows", 8),
    )
    kwargs = {"mode": "test"}
    kwargs_json, kwargs_hash = compiler._compile_kwargs_json_key(kwargs)

    payload = compiler._compile_disk_cache_payload(
        compile_callable,
        test_explicit_cache_payload_includes_device_uuid,
        (),
        kwargs,
        compile_spec,
    )

    assert len(payload) == 11
    assert payload[0] == "b12x_cute_compile_cache_v6_explicit_spec"
    assert payload[4] == device_uuid
    assert payload[5:11] == (
        compile_spec.hash_key,
        compile_spec.json_key,
        kwargs_hash,
        kwargs_json,
        compile_options,
        compile_environment,
    )


def test_uuid_unavailable_disables_disk_cache(monkeypatch):
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    payload = (
        "b12x_cute_compile_cache_v3",
        ("function", "test", "kernel"),
        "package",
        "toolchain",
        None,
        (),
        (),
        (),
        (),
    )

    assert not compiler._cute_compile_disk_cache_enabled_for_payload(payload)


def test_explicit_memory_cache_hit_skips_freeze_and_disk_payload(monkeypatch):
    cute = pytest.importorskip("cutlass.cute")
    compile_callable = object()
    compiled = object()
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.uuid.hot_path",
        1,
        ("rows", 8),
    )
    monkeypatch.setattr(cute, "compile", compile_callable)
    monkeypatch.setattr(
        compiler,
        "_device_uuid_key",
        lambda _ordinal: (_ for _ in ()).throw(
            AssertionError("memory hit probed the device UUID")
        ),
    )
    monkeypatch.setattr(compiler, "_memory_cache_get", lambda key: compiled)
    monkeypatch.setattr(
        compiler,
        "_compile_disk_cache_payload",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("memory hit rebuilt the disk payload")
        ),
    )
    runtime_control = importlib.import_module("b12x._lib.runtime_control")

    with runtime_control.kernel_resolution_guard("cached compile remains launchable"):
        assert (
            compiler.compile(
                test_explicit_memory_cache_hit_skips_freeze_and_disk_payload,
                compile_spec=compile_spec,
            )
            is compiled
        )


def test_frozen_memory_miss_rejects_before_disk_cache_load(monkeypatch):
    cute = pytest.importorskip("cutlass.cute")
    runtime_control = importlib.import_module("b12x._lib.runtime_control")
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.freeze.disk_hit",
        1,
        ("rows", 8),
    )
    monkeypatch.setattr(cute, "compile", object())
    monkeypatch.setattr(compiler, "_memory_cache_get", lambda _key: None)
    monkeypatch.setattr(
        compiler,
        "_compile_disk_cache_payload",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("frozen miss built a persistent-cache payload")
        ),
    )
    monkeypatch.setattr(
        compiler,
        "_load_cute_compile_from_disk",
        lambda _key: (_ for _ in ()).throw(
            AssertionError("frozen miss loaded a persistent module")
        ),
    )

    with runtime_control.kernel_resolution_guard("disk hits must not bypass freeze"):
        with pytest.raises(runtime_control.KernelResolutionFrozenError):
            compiler.compile(
                test_frozen_memory_miss_rejects_before_disk_cache_load,
                compile_spec=compile_spec,
            )


def test_v6_semantic_payload_matches_manifest_contract(monkeypatch):
    device_uuid = ("device_uuid", "gpu-contract")
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 0)
    monkeypatch.setattr(compiler, "_device_uuid_key", lambda ordinal: device_uuid)
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: (
            "a" * 64,
            (("python", "cpython", (3, 12, 0)),),
            ("--opt-level=2",),
            (("CUTE_DSL_ARCH", "sm_120"),),
        ),
    )
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.uuid.manifest",
        1,
        ("rows", 8),
    )
    payload = compiler._compile_disk_cache_payload(
        object(),
        test_v6_semantic_payload_matches_manifest_contract,
        (),
        {"mode": "test"},
        compile_spec,
    )
    # The historical validation.cutlass_migration importers were removed.
    # Assert the published semantic manifest directly against its inputs;
    # do not use the serializer under test to construct the expected fields.
    target = test_v6_semantic_payload_matches_manifest_contract
    kwargs_json = '{"mode":"test"}'
    expected = {
        "cache_format": "b12x_cute_compile_cache_v6_explicit_spec",
        "target": {"kind": "function", "module": target.__module__,
                   "qualname": target.__qualname__},
        "device_uuid": ["device_uuid", "gpu-contract"],
        "compile_spec_hash": compile_spec.hash_key,
        "compile_spec": json.loads(compile_spec.json_key),
        "compile_kwargs_hash": hashlib.sha256(kwargs_json.encode()).hexdigest(),
        "compile_kwargs": {"mode": "test"},
        "compile_options": ["--opt-level=2"],
        "compile_environment": [["CUTE_DSL_ARCH", "sm_120"]],
    }
    manifest = compiler._build_compile_manifest("a" * 64, payload, target, b"ELF fixture")
    assert manifest["semantic_payload"] == expected
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False)
    assert manifest["semantic_key"] == hashlib.sha256(encoded.encode()).hexdigest()


def _write_cache_fixture(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cache_key: str = "a" * 64,
    payload: tuple[object, ...] = ("payload",),
    schema: str = "b12x._lib.compile_manifest.v3",
) -> tuple[Path, Path]:
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(root))
    object_path = compiler._cache_object_path(cache_key)
    manifest_path = compiler._cache_manifest_path(cache_key)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_bytes = b"ELF fixture"
    object_path.write_bytes(object_bytes)
    manifest_path.write_text(
        json.dumps(
            {
                "schema": schema,
                "cache_key": cache_key,
                "cache_payload_repr": repr(payload),
                "object_bytes": len(object_bytes),
                "object_sha256": hashlib.sha256(object_bytes).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    return object_path, manifest_path


def test_disk_object_validation_binds_manifest_payload_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = ("payload", 1)
    object_path, _ = _write_cache_fixture(
        tmp_path, monkeypatch, payload=payload
    )
    assert compiler._validated_cute_compile_object_bytes("a" * 64, payload) == (
        b"ELF fixture"
    )
    assert compiler._validated_cute_compile_object_bytes(
        "a" * 64, ("different",)
    ) is None

    object_path.write_bytes(b"corrupt")
    assert compiler._validated_cute_compile_object_bytes("a" * 64, payload) is None


def test_disk_object_validation_accepts_legacy_sparkinfer_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = ("payload", 1)
    _write_cache_fixture(
        tmp_path,
        monkeypatch,
        payload=payload,
        schema="sparkinfer._lib.compile_manifest.v3",
    )
    assert compiler._validated_cute_compile_object_bytes("a" * 64, payload) == (
        b"ELF fixture"
    )


def test_disk_object_validation_fails_closed_without_valid_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = ("payload",)
    _, manifest_path = _write_cache_fixture(
        tmp_path, monkeypatch, payload=payload
    )
    manifest_path.unlink()
    assert compiler._validated_cute_compile_object_bytes("a" * 64, payload) is None

    _, manifest_path = _write_cache_fixture(
        tmp_path, monkeypatch, payload=payload
    )
    manifest_path.write_text("not json", encoding="utf-8")
    assert compiler._validated_cute_compile_object_bytes("a" * 64, payload) is None
