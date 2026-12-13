"""Security, README accuracy, and RegistryPanel path tests."""
from __future__ import annotations

from pathlib import Path


def test_no_hardcoded_grafana_password():
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    makefile = Path("Makefile").read_text(encoding="utf-8")
    readme = Path("README.md").read_text(encoding="utf-8")
    env_example = Path(".env.example").read_text(encoding="utf-8")

    for name, content in [
        ("docker-compose.yml", compose),
        ("Makefile", makefile),
        ("README.md", readme),
        (".env.example", env_example),
    ]:
        assert "lungcancerAI2024" not in content, f"Hardcoded Grafana password found in {name}"

    assert "${GF_SECURITY_ADMIN_PASSWORD" in compose
    assert "GF_SECURITY_ADMIN_PASSWORD=" in env_example


def test_readme_mismatches_fixed():
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "clinical-grade" not in readme.lower()
    assert ":5173" not in readme
    assert "segmentation/inference.py" not in readme
    assert "checkpoints_3d/" in readme
    assert ":3000" in readme


def test_registry_panel_points_to_backend_experiments_registry():
    panel = Path("frontend/src/panels/RegistryPanel.tsx").read_text(encoding="utf-8")
    assert "backend/experiments/models_registry.json" in panel
    assert "checkpoints/models_registry.json" not in panel
    assert "0.942" not in panel
