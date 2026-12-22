"""Check public model IDs without altering any saved order or export checksum."""

import json

import pytest
from test_export import checkpoint, digest

from nmoe.catalog import MODELS, load_order, model_key, plan
from nmoe.cli import main, parser
from nmoe.export import export
from nmoe.hub import manifest
from nmoe.training.__main__ import parser as training_parser


@pytest.mark.parametrize("key", list(MODELS))
def test_model_selection(key):
    spec = MODELS[key]
    name = spec["name"]
    assert spec["repo"] == "Transl/Nested-MoE-" + name
    assert plan(name) == plan(key)
    assert manifest(name) == manifest(key)
    assert load_order(name) == load_order(key)
    cli = parser()
    trainer = training_parser()
    for value in (name, name.lower(), spec["repo"], key):
        assert model_key(value) == key
        for args in (
            ["plan"],
            ["memory"],
            ["download", "--dry-run"],
            ["export", "--source", "full", "--experts", "64"],
            ["verify", "full"],
        ):
            assert cli.parse_args([*args, "--model", value]).model == key
        opts = trainer.parse_args(["prepare", "--model", value, "--work-dir", "run"])
        assert opts.model == key


def test_list_and_errors(capsys):
    main(["list"])
    lines = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[0] for row in lines] == [s["name"] for s in MODELS.values()]
    assert len({s["name"].casefold() for s in MODELS.values()}) == len(MODELS)
    for bad in ("Qwen3.5", "35B", "someone/Nested-MoE-Qwen3.5-35B-A3B"):
        with pytest.raises(SystemExit) as error:
            main(["plan", "--model", bad])
        assert error.value.code == 2
        assert "nmoe list" in capsys.readouterr().err


def test_export_ids_preserve_checkpoint_bytes(tmp_path, capsys):
    source = tmp_path / "full"
    checkpoint(source, "q4")
    old = tmp_path / "old"
    new = tmp_path / "new"
    export("q4", source, old, [77])
    main(
        [
            "export",
            "--model",
            "Qwen4-35B-A3B",
            "--source",
            str(source),
            "--experts",
            "77",
            "--output",
            str(new),
        ]
    )
    (result,) = json.loads(capsys.readouterr().out)
    assert result["model"] == "Qwen4-35B-A3B"
    assert digest(old / "M77") == digest(new / "M77")
    main(["verify", str(new / "M77")])
    assert json.loads(capsys.readouterr().out)["model"] == "Qwen4-35B-A3B"
