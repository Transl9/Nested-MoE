"""A local Hub mirror exercises revision pinning, streaming and content failures."""

import shutil
from types import SimpleNamespace

import huggingface_hub
import pytest
from test_export import checkpoint, digest

from nmoe import hub
from nmoe.checkpoint import sha256
from nmoe.export import export, verify

COMMIT = "a" * 40


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    local = tmp_path / "origin"
    checkpoint(local, "q4")
    (local / "private.log").unlink()
    files = {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in local.iterdir()}
    history = []

    def info(**kwargs):
        assert kwargs["repo_id"] == "Transl/Nested-MoE-Qwen4-35B-A3B"
        return SimpleNamespace(
            sha=COMMIT,
            siblings=[
                SimpleNamespace(
                    rfilename=n, size=m["size"], lfs=SimpleNamespace(sha256=m["sha256"])
                )
                for n, m in files.items()
            ],
        )

    def fetch(repo_id, filename, revision, local_dir):
        assert revision == COMMIT
        history.append((filename, len(list(local_dir.glob("*.safetensors")))))
        dest = local_dir / filename
        shutil.copyfile(local / filename, dest)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=info))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    monkeypatch.setattr(hub, "manifest", lambda model: files)
    return local, history


def test_full_and_streaming_match(mirror, tmp_path):
    src, history = mirror
    out = tmp_path / "download"
    assert hub.download("q4", out)["revision"] == COMMIT
    assert digest(out) == digest(src)
    export("q4", out, tmp_path / "normal", [80])
    history.clear()
    hub.download("q4", tmp_path / "streamed", experts=80)
    assert all(n == 0 for _, n in history)
    a, b = tmp_path / "normal/M80", tmp_path / "streamed/M80"
    assert verify(a) == verify(b)
    assert digest(a) == digest(b)
    with pytest.raises(FileExistsError):
        hub.download("q4", tmp_path / "streamed", experts=80)


def test_bad_bytes_never_published(mirror, tmp_path):
    src, _ = mirror
    (src / "weights-2.safetensors").write_bytes(b"partial")
    out = tmp_path / "streamed"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        hub.download("q4", out, experts=80)
    assert not list(out.iterdir())


def test_real_hub_client_offline(tmp_path):
    """Run the CLI through the installed Hub client, including a resumed full download."""
    import json
    import os
    import subprocess
    import sys

    from loopback import serve

    from nmoe.catalog import HERE, MODELS

    src = tmp_path / "origin"
    checkpoint(src, "q4")
    (src / "private.log").unlink()
    files = {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in src.iterdir()}
    package = tmp_path / "src" / "nmoe"
    shutil.copytree(HERE, package, ignore=shutil.ignore_patterns("__pycache__"))
    (package / "manifests" / "q4.json").write_text(json.dumps(files))
    out = tmp_path / "model"
    partial = tmp_path / (".model.q4." + COMMIT[:12] + ".partial")
    partial.mkdir()
    shutil.copyfile(src / "weights-0.safetensors", partial / "weights-0.safetensors")
    seen = []
    with serve(MODELS["q4"]["repo"], src, files, seen, "/local") as url:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING_FACE_"))}
        env.update(
            PYTHONPATH=str(package.parent),
            HF_ENDPOINT=url,
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HOME=str(tmp_path / "home"),
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_XET="1",
            NO_PROXY="127.0.0.1",
            no_proxy="127.0.0.1",
        )

        def run(*args):
            result = subprocess.run(
                [sys.executable, "-m", "nmoe", "download", "--model", "q4", *args],
                check=False,
                env=env,
                cwd=tmp_path,
                timeout=60,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr[-1200:]
            assert json.loads(result.stdout)["revision"] == COMMIT

        run("--experts", "77", "--dry-run")
        assert not seen and not out.exists()
        run("--output", str(out))
        assert digest(out) == digest(src)
        assert ("GET", "weights-0.safetensors") not in seen
        seen.clear()
        run("--revision", COMMIT, "--experts", "80", "--output", str(tmp_path / "one"))
        assert sorted(f for method, f in seen if method == "GET") == sorted(files)
        export("q4", out, tmp_path / "multi", [80])
        assert digest(tmp_path / "one/M80") == digest(tmp_path / "multi/M80")


def test_manual_download_and_late_corruption(mirror, tmp_path):
    local, _ = mirror
    d = hub.verify_source("q4", local)
    assert d["hashed_weights"]
    p = local / "weights-2.safetensors"
    raw = p.read_bytes()
    p.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert not hub.verify_source("q4", local, fast=True)["hashed_weights"]
    with pytest.raises(ValueError, match="Source SHA-256"):
        hub.verify_source("q4", local)
    p.unlink()
    with pytest.raises(ValueError, match="Missing source file"):
        hub.verify_source("q4", local, fast=True)


def stop_after_second(_width, n, _total):
    if n == 2:
        raise InterruptedError("Stopped transfer.")


def test_resume_streamed_shards(mirror, tmp_path):
    source, history = mirror
    out = tmp_path / "streamed"
    with pytest.raises(InterruptedError):
        hub.download("q4", out, experts=77, resume=True, progress=stop_after_second)
    assert not (out / "M77").exists()
    progress = next(out.glob(".*.partial"))
    assert len(list((progress / "ready").glob("*.safetensors"))) == 2
    history.clear()
    hub.download("q4", out, experts=77, resume=True)
    assert [name for name, _ in history if name.endswith(".safetensors")] == [
        "weights-2.safetensors"
    ]
    assert not progress.exists()
    export("q4", source, tmp_path / "normal", [77])
    assert digest(out / "M77") == digest(tmp_path / "normal/M77")
    assert verify(out / "M77")["hashed_weights"]


@pytest.mark.parametrize("failure", ["corrupt", "mixed", "link", "foreign", "missing"])
def test_resume_checks_partial_files(mirror, tmp_path, failure):
    import json

    from nmoe.checkpoint import write_json

    out = tmp_path / "streamed"
    with pytest.raises(InterruptedError):
        hub.download("q4", out, experts=77, resume=True, progress=stop_after_second)
    progress = next(out.glob(".*.partial"))
    shard = progress / "ready/weights-0.safetensors"
    receipt = progress / (shard.name + ".json")
    if failure == "corrupt":
        data = shard.read_bytes()
        shard.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    if failure == "mixed":
        body = json.loads(receipt.read_text())
        body["identity"][3] = 80
        write_json(receipt, body)
    if failure == "link":
        (progress / "ready/config.json").symlink_to(shard)
    if failure == "foreign":
        (progress / "ready/private.txt").write_text("unexpected")
    if failure == "missing":
        receipt.unlink()
    with pytest.raises(ValueError):
        hub.download("q4", out, experts=77, resume=True)
    assert not (out / "M77").exists()


def test_stream_crash_after_receipt(mirror, tmp_path):
    src, history = mirror
    out = tmp_path / "export"
    with pytest.raises(InterruptedError):
        hub.download("q4", out, experts=80, resume=True, progress=stop_after_second)
    progress = next(out.glob(".*.partial"))
    (progress / "ready/weights-1.safetensors").unlink()
    history.clear()
    hub.download("q4", out, experts=80, resume=True)
    assert [name for name, _ in history if name.endswith(".safetensors")] == [
        "weights-1.safetensors",
        "weights-2.safetensors",
    ]
    export("q4", src, tmp_path / "normal", [80])
    assert digest(out / "M80") == digest(tmp_path / "normal/M80")


def test_resume_invalid_or_concurrent(mirror, tmp_path):
    from nmoe.resume import progress_folder

    out = tmp_path / "export"
    out.mkdir()
    with pytest.raises(ValueError, match="Supply --experts"):
        hub.download("q4", out, resume=True)
    with (
        progress_folder(out / "M80", "q4", COMMIT),
        pytest.raises(RuntimeError, match="Another download"),
    ):
        hub.download("q4", out, experts=80, resume=True)


def test_dry_run_uses_only_hub_metadata(mirror, tmp_path):
    source, history = mirror
    folder = tmp_path / "no-write"
    info = hub.download("q4", folder, experts=77, dry_run=True)
    assert not folder.exists() and not history
    assert info["revision"] == COMMIT and info["experts"] == 77
    assert info["metadata_only"] is True
    assert info["input_files"] == len(list(source.iterdir()))
    assert info["download_bytes"] == sum(p.stat().st_size for p in source.iterdir())
    with pytest.raises(ValueError, match="output"):
        hub.download("q4")


def test_exact_revision_must_match(mirror):
    _, history = mirror
    assert hub.download("q4", revision=COMMIT, dry_run=True)["revision"] == COMMIT
    with pytest.raises(ValueError, match="requested revision"):
        hub.download("q4", revision="b" * 40, dry_run=True)
    assert not history


@pytest.mark.parametrize("kind", ["revision", "missing", "size", "digest"])
def test_dry_run_rejects_invalid_release(mirror, monkeypatch, kind):
    _, history = mirror
    api = huggingface_hub.HfApi()
    listing = api.model_info(repo_id="Transl/Nested-MoE-Qwen4-35B-A3B")
    if kind == "revision":
        listing.sha = "main"
    elif kind == "missing":
        listing.siblings.pop()
    elif kind == "size":
        listing.siblings[0].size += 1
    else:
        listing.siblings[0].lfs.sha256 = "0" * 64
    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda **kw: listing)
    )
    with pytest.raises(ValueError):
        hub.download("q4", dry_run=True)
    assert not history


@pytest.mark.parametrize("stream", [True, False])
def test_large_mirror_ranges_resume(mirror, tmp_path, monkeypatch, stream):
    """Use real headers, transfers and a broken interval with a small threshold."""
    from loopback import serve

    from nmoe import ranges
    from nmoe.catalog import MODELS

    src, _ = mirror
    files = hub.manifest("q4")
    name = "weights-1.safetensors"
    size = files[name]["size"]
    step = size // 4
    repo = MODELS["q4"]["repo"]
    monkeypatch.setattr(ranges, "HTTP_LIMIT", 32_768)
    monkeypatch.setattr(ranges, "RANGE_BYTES", step)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    original = ranges.read_part
    endpoint = huggingface_hub.hf_hub_url
    calls, spans = [], []

    def interrupt(url, start, stop, total, dst):
        if url.endswith("/" + name) and start == step:
            dst.write(b"interrupted")
            raise InterruptedError
        original(url, start, stop, total, dst)

    out = tmp_path / "out"
    kwargs = {"experts": 77, "resume": True} if stream else {}
    with serve(repo, src, files, calls, "/local", ranges=spans) as url:
        monkeypatch.setattr(
            huggingface_hub, "hf_hub_url", lambda *a, **k: endpoint(*a, **k, endpoint=url)
        )
        monkeypatch.setattr(ranges, "read_part", interrupt)
        with pytest.raises(InterruptedError):
            hub.download("q4", out, **kwargs)
        assert not (out / "M77" if stream else out).exists()
        part = next(tmp_path.rglob(name + ".ranges"))
        assert part.stat().st_size == step
        monkeypatch.setattr(ranges, "read_part", original)
        hub.download("q4", out, **kwargs)
    assert [(a, b) for f, a, b in spans if f == name] == [
        (a, min(size, a + step)) for a in range(0, size, step)
    ]
    assert ("HEAD", name) in calls and not part.exists()
    if stream:
        export("q4", src, tmp_path / "normal", [77])
        assert digest(tmp_path / "normal/M77") == digest(out / "M77")
    else:
        assert digest(src) == digest(out)


def test_prefer_native_xet_and_reject_stale_metadata(monkeypatch, tmp_path):
    from nmoe import ranges

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", False)
    size = ranges.HTTP_LIMIT + 1
    meta = SimpleNamespace(commit_hash=COMMIT, size=size, xet_file_data=object())
    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", lambda url: meta)
    dst = tmp_path / "part.safetensors"
    args = ("local/model", COMMIT, dst, {"size": size})
    assert not ranges.large_file(*args)
    meta.commit_hash = "c" * 40
    with pytest.raises(ValueError, match="metadata"):
        ranges.large_file(*args)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["link", "checksum", "ignored", "wrong_range", "oversized"])
def test_range_corruption_never_published(tmp_path, monkeypatch, failure):
    from contextlib import nullcontext

    from nmoe import ranges

    monkeypatch.setattr(ranges, "HTTP_LIMIT", 4)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", True)
    dst = tmp_path / "large.bin"
    part = tmp_path / "large.bin.ranges"
    other = tmp_path / "original"
    other.write_bytes(b"original")
    if failure == "link":
        part.symlink_to(other)
    response = SimpleNamespace(
        headers={"Content-Range": "bytes 1-8/9" if failure == "wrong_range" else "bytes 0-7/8"},
        status_code=200 if failure == "ignored" else 206,
        iter_bytes=lambda n: iter([b"corrupted" if failure == "oversized" else b"tampered"]),
    )
    monkeypatch.setattr(huggingface_hub.utils, "hf_raise_for_status", lambda r: None)
    monkeypatch.setattr(
        huggingface_hub.utils, "http_stream_backoff", lambda *a, **k: nullcontext(response)
    )
    with pytest.raises(ValueError, match="partial|byte range|Checksum"):
        ranges.large_file(
            "local/model",
            COMMIT,
            dst,
            {"size": 8, "sha256": sha256(other)},
            partial_dir=tmp_path,
        )
    assert not dst.exists() and other.read_bytes() == b"original"


def test_missing_hub_dependencies_report_hub_extra(tmp_path, monkeypatch, capsys):
    import sys

    from nmoe.cli import main
    from nmoe.resume import progress_folder

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(SystemExit) as hub_err:
        main(["download", "--model", "q4", "--dry-run"])
    assert hub_err.value.code == 1
    err = capsys.readouterr().err
    assert "python -m pip install '.[hub]'" in err
    assert "usage:" not in err
    assert "PyTorch" not in err and "-e " not in err

    monkeypatch.setitem(sys.modules, "filelock", None)
    with (
        pytest.raises(RuntimeError, match=r"python -m pip install '\.\[hub\]'"),
        progress_folder(tmp_path / "M80", "q4", COMMIT),
    ):
        pass
