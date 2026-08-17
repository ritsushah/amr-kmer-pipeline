"""Host-side Phase 0 checks for project layout and container definition."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_required_directories_exist() -> None:
    expected = (
        ROOT / "data" / "raw",
        ROOT / "data" / "processed",
        ROOT / "data" / "outputs",
        ROOT / "src",
        ROOT / "tests",
        ROOT / "scripts",
    )
    missing = [str(path) for path in expected if not path.is_dir()]
    assert not missing, f"Missing directories: {missing}"


def test_phase0_files_exist() -> None:
    expected = (
        ROOT / "Dockerfile",
        ROOT / "docker-compose.yml",
        ROOT / "requirements.txt",
        ROOT / "environment.yml",
        ROOT / ".gitignore",
        ROOT / ".dockerignore",
        ROOT / "README.md",
        ROOT / "scripts" / "smoke_test.sh",
        ROOT / "src" / "__init__.py",
    )
    missing = [str(path) for path in expected if not path.is_file()]
    assert not missing, f"Missing Phase 0 files: {missing}"


def test_requirements_include_core_dependencies() -> None:
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for package in (
        "pandas",
        "numpy",
        "scikit-learn",
        "xgboost",
        "shap",
        "requests",
        "pytest",
    ):
        assert package in text, f"{package} missing from requirements.txt"


def test_environment_yml_includes_kmc() -> None:
    text = (ROOT / "environment.yml").read_text(encoding="utf-8").lower()
    assert "kmc" in text
    assert "bioconda" in text


def test_dockerfile_is_multistage_and_installs_kmc() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8").lower()
    assert "as kmc-builder" in text
    assert "as runtime" in text
    assert "kmc" in text
    assert "python:3.11" in text
    assert "requirements.txt" in text
    assert "libstdc++" in text
    assert "ld_library_path" in text


def test_smoke_script_invokes_kmc_and_python() -> None:
    script = ROOT / "scripts" / "smoke_test.sh"
    text = script.read_text(encoding="utf-8")
    assert "kmc" in text
    assert "kmc_tools" in text
    assert "importlib" in text
    assert script.stat().st_mode & 0o111, "scripts/smoke_test.sh must be executable"


def test_package_version_is_defined() -> None:
    from src import __version__

    assert isinstance(__version__, str)
    assert __version__


@pytest.mark.parametrize(
    "package",
    ["numpy", "pandas", "sklearn", "xgboost", "shap", "requests"],
)
def test_optional_local_imports(package: str) -> None:
    """Skip when run on a host without the scientific stack; required in-container."""
    try:
        pytest.importorskip(package)
    except Exception:
        pytest.skip(f"{package} is installed but failed to import (e.g. missing OpenMP)")
