"""The optional-input helpers skip only for the input they name; everything else fails."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from .conftest import require_env, require_module, require_mount

ROOT = Path(__file__).parents[1]


def test_require_env_returns_a_set_value_and_skips_only_when_unset(monkeypatch):
    monkeypatch.setenv("B12X_TEST_OPTIONAL_INPUT", "/some/path")
    assert require_env("B12X_TEST_OPTIONAL_INPUT") == "/some/path"
    monkeypatch.delenv("B12X_TEST_OPTIONAL_INPUT")
    with pytest.raises(pytest.skip.Exception, match="B12X_TEST_OPTIONAL_INPUT is not set"):
        require_env("B12X_TEST_OPTIONAL_INPUT")


def test_require_module_checks_the_top_level_package_only():
    require_module("json")
    require_module("json.no_such_submodule")  # installed package: the import itself must fail later
    with pytest.raises(pytest.skip.Exception, match="'b12x_no_such_package' is not installed"):
        require_module("b12x_no_such_package.sub")


def test_require_mount_skips_for_an_absent_root_only(tmp_path):
    require_mount(tmp_path)
    with pytest.raises(pytest.skip.Exception, match="is not mounted"):
        require_mount(tmp_path / "absent")


def _run(tmp_path, body):
    case = tmp_path / "test_case.py"
    case.write_text("from tests.conftest import require_env, require_module, require_mount\n" + textwrap.dedent(body))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", str(ROOT / "pyproject.toml"),
         "--rootdir", str(ROOT), str(case)],
        cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    return result.returncode, result.stdout + result.stderr


@pytest.mark.parametrize("body", [
    # a required file inside a mounted root
    """
    def test_case(tmp_path):
        require_mount(tmp_path)
        (tmp_path / "required.bin").read_bytes()
    """,
    # a set variable pointing at a path that does not exist
    """
    import os
    def test_case(tmp_path, monkeypatch):
        monkeypatch.setenv("B12X_TEST_OPTIONAL_INPUT", str(tmp_path / "gone"))
        open(require_env("B12X_TEST_OPTIONAL_INPUT")).read()
    """,
    # a missing submodule of an installed package
    """
    def test_case():
        require_module("json")
        import json.no_such_submodule
    """,
    # an unset variable read without the helper, and an unrelated KeyError
    """
    import os
    def test_case():
        os.environ["B12X_TEST_UNGUARDED_INPUT"]
    """,
    # a real failure raised while handling a missing optional module
    """
    def test_case():
        try:
            import b12x_no_such_package
        except ModuleNotFoundError:
            assert 1 == 2
    """,
])
def test_missing_required_inputs_and_real_failures_fail(tmp_path, body):
    code, output = _run(tmp_path, body)
    assert code == 1 and "1 failed" in output and "skipped" not in output, output


def test_missing_optional_input_reports_its_name(tmp_path):
    code, output = _run(tmp_path, """
    def test_case(tmp_path):
        require_mount(tmp_path / "absent")
    """ )
    assert code == 0 and "1 skipped" in output, output
