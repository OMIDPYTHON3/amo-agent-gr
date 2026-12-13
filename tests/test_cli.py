from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from amo_agent.cli.app import build_parser, main
from amo_agent.core.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_parser_has_all_commands():
    parser = build_parser()
    help_text = parser.format_help()
    for command in ("chat", "character", "provider", "task", "memory", "scheduler", "notify", "plugin", "config", "doctor"):
        assert command in help_text


def test_main_help_runs():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert "amo-agent-gr" in result.stdout
    assert "character" in result.stdout


def test_cli_character_and_provider_flow(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    prefix = ["--config", str(config_file)]
    assert main([*prefix, "character", "list"]) == 0
    assert main([*prefix, "character", "create", "--name", "Clira", "--age", "28", "--interests", "math, chess", "--activate"]) == 0
    assert main([*prefix, "provider", "add", "--name", "local", "--type", "openai_compatible", "--base-url", "http://127.0.0.1:9/v1", "--model", "test-model", "--api-key", "env:TEST_KEY"]) == 0
    config = load_config(config_file)
    assert "local" in config.providers
    assert config.providers["local"].model == "test-model"
    assert config.active_character
    assert main([*prefix, "provider", "use", "local"]) == 0
    assert load_config(config_file).active_provider == "local"
    output = capsys.readouterr().out
    assert "Clira" in output or "local" in output


def test_cli_memory_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    prefix = ["--config", str(config_file)]
    assert main([*prefix, "memory", "add", "The user collects vintage maps", "--category", "interest"]) == 0
    assert main([*prefix, "memory", "search", "maps"]) == 0
    export = tmp_path / "memories.json"
    assert main([*prefix, "memory", "export", "--output", str(export)]) == 0
    assert export.exists()


def test_doctor_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    assert main(["doctor"]) == 0


def test_cli_presets_and_parameter_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    prefix = ["--config", str(config_file)]
    assert main([*prefix, "provider", "add", "--name", "p1", "--type", "openai_compatible", "--model", "m1", "--base-url", "http://127.0.0.1:9/v1"]) == 0
    assert main([*prefix, "provider", "preset", "set", "creative", "--params-json", '{"temperature": 0.9}']) == 0
    assert main([*prefix, "provider", "preset", "apply", "p1", "creative"]) == 0
    assert main([*prefix, "provider", "params", "p1", "--set-json", '{"top_p": 0.5}']) == 0
    assert main([*prefix, "provider", "params", "p1"]) == 0
    config = load_config(config_file)
    provider = config.providers["p1"]
    assert provider.preset == "creative"
    assert provider.params.top_p == 0.5
    effective = config.effective_params("p1", model="m1")
    assert effective.temperature == 0.9
    assert effective.top_p == 0.5
    assert main([*prefix, "provider", "preset", "remove", "creative"]) == 0
    assert "creative" not in load_config(config_file).presets


def test_cli_memory_edit(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    prefix = ["--config", str(config_file)]
    assert main([*prefix, "memory", "add", "Original memory content", "--category", "user"]) == 0
    export = tmp_path / "memory.json"
    assert main([*prefix, "memory", "export", "--output", str(export)]) == 0
    memory_id = json.loads(export.read_text())[0]["id"]
    assert main([*prefix, "memory", "edit", memory_id, "--content", "Edited memory content", "--importance", "0.9"]) == 0
    assert main([*prefix, "memory", "search", "Edited"]) == 0


def test_cli_personality_reset_history_and_deactivate(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    prefix = ["--config", str(config_file)]
    assert main([*prefix, "character", "create", "--name", "Alpha", "--activate"]) == 0
    assert main([*prefix, "character", "create", "--name", "Beta"]) == 0
    assert main([*prefix, "character", "edit", "Alpha", "--trait", "humor=0.8", "--no-auto-adapt", "--reset-personality"]) == 0
    assert main([*prefix, "character", "history", "Alpha"]) == 0
    assert main([*prefix, "character", "deactivate", "Alpha"]) == 0
    config = load_config(config_file)
    assert config.active_character
    active = config.active_character
    assert main([*prefix, "character", "show", active]) == 0
