"""Colab bootstrap regression checks with synthetic venv and subprocesses."""
from pathlib import Path
import json
import subprocess

import pytest

from runtime_tools import setup_env as setup


@pytest.fixture
def fake_setup(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    target = tmp_path / "env"
    python = target / "bin/python"
    pins = {"PyYAML": "6.0.4", "sentencepiece": "0.2.1", **setup.TORCH}
    for name, raw in zip(setup.PIN_FILES, (b"PyYAML==6.0.4\n", b"sentencepiece==0.2.1\n",
                                          b"torch==2.9.1+cu128\ntorchvision==0.24.1+cu128\n"), strict=True):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    class Fake:
        def __init__(self):
            self.has_pip = False
            self.versions = {}
            self.calls = []
            self.failure = None
            self.created = 0

        def create(self):
            python.parent.mkdir(parents=True, exist_ok=True)
            python.touch()
            (target / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
            self.created += 1

        def run(self, command, **kwargs):
            self.calls.append(command)
            if command[0] == "mock-uv":
                assert command[command.index("--python") + 1] == str(python)
                assert command[-1] == "pip"
                self.has_pip = True
            else:
                assert Path(command[0]) == python
                if command[1:4] == ["-I", "-B", "-c"]:
                    installed = {name: self.versions.get(name) for name in pins}
                    report = {"prefix": str(target), "base_prefix": str(tmp_path), "python": [3, 12],
                              "versions": installed}
                    return subprocess.CompletedProcess(command, 0, json.dumps(report), "")
                if "ensurepip" in command:
                    self.has_pip = True
                elif "--version" in command and not self.has_pip:
                    return subprocess.CompletedProcess(command, 1, "", "No module named pip")
                elif self.failure and self.failure in command:
                    return subprocess.CompletedProcess(command, 2, "", "denied https://user:secret@example.com/wheel")
                elif "install" in command:
                    self.versions.update(setup.TORCH if setup.TORCH_INDEX in command else pins)
            return subprocess.CompletedProcess(command, 0, "", "")

    fake = Fake()

    class Builder:
        def __init__(self, *, with_pip):
            assert not with_pip

        def create(self, path):
            assert path == target
            fake.create()

    monkeypatch.setattr(setup, "ROOT", root)
    monkeypatch.setattr(setup.venv, "EnvBuilder", Builder)
    monkeypatch.setattr(setup.shutil, "which", lambda name: "mock-uv" if name == "uv" else None)
    monkeypatch.setattr(setup.subprocess, "run", fake.run)
    return fake, target, python, pins


def test_fresh_venv_without_system_pip_checks_wheels_in_target(fake_setup):
    fake, target, python, pins = fake_setup
    setup.setup_environment(target)
    assert fake.created == 1 and fake.has_pip
    wheels = [command for command in fake.calls if "--check-wheels" in command]
    assert len(wheels) == 1 and wheels[0][0] == str(python)
    assert fake.versions == pins and (target / setup.MARKER).is_file()


@pytest.mark.parametrize("has_pip", [True, False])
def test_interrupted_install_reuses_existing_venv_and_cuda_wheels(fake_setup, has_pip):
    fake, target, _, _ = fake_setup
    fake.create()
    fake.has_pip = has_pip
    fake.versions.update(setup.TORCH)
    setup.setup_environment(target)
    assert fake.created == 1
    assert sum(command[0] == "mock-uv" for command in fake.calls) == (0 if has_pip else 1)
    assert not any(setup.TORCH_INDEX in command for command in fake.calls)
    assert (target / setup.MARKER).is_file()


def test_missing_uv_falls_back_to_ensurepip_in_target(fake_setup, monkeypatch):
    fake, target, python, _ = fake_setup
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    setup.setup_environment(target)
    assert [str(python), "-I", "-B", "-m", "ensurepip", "--upgrade"] in fake.calls


@pytest.mark.parametrize(("failed_argument", "diagnostic"), [
    ("--check-wheels", "Wheel compatibility"),
    (f"{setup.PYPI}/simple", "Dependency installation"),
    ("check", "Dependency check"),
])
def test_failure_leaves_no_success_marker(fake_setup, failed_argument, diagnostic):
    fake, target, _, _ = fake_setup
    fake.create()
    fake.has_pip = True
    fake.failure = failed_argument
    marker = target / setup.MARKER
    marker.write_text("old marker")
    with pytest.raises(setup.SetupError, match=diagnostic) as caught:
        setup.setup_environment(target)
    assert not marker.exists()
    assert "<url>" in str(caught.value) and "user:secret" not in str(caught.value)


def test_complete_venv_reruns_without_install_even_if_marker_missing(fake_setup):
    fake, target, _, pins = fake_setup
    fake.create()
    fake.has_pip = True
    fake.versions.update(pins)
    for _ in range(2):
        setup.setup_environment(target)
        assert (target / setup.MARKER).is_file()
    assert all("install" not in command and "--check-wheels" not in command for command in fake.calls)
