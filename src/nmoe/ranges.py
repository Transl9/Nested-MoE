"""Read very large unsplit tensors from a Hub mirror that offers byte ranges.

Use the normal Hub/Xet path if the service advertises Xet support. Some
mirrors only serve HTTP. Check the exact interval on every reply, and never
publish a partial file before checking its full SHA-256.
"""

import os
import stat
import sys

from .checkpoint import CHUNK, sha256

RANGE_BYTES = 256 << 20
HTTP_LIMIT = 50_000_000_000


def read_part(url, start, stop, total, dst):
    from huggingface_hub import constants
    from huggingface_hub.utils import build_hf_headers, hf_raise_for_status, http_stream_backoff

    span = f"{start}-{stop - 1}"
    headers = build_hf_headers()
    headers.update({"Range": "bytes=" + span, "Accept-Encoding": "identity"})
    with http_stream_backoff(
        "GET", url, headers=headers, timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT
    ) as reply:
        hf_raise_for_status(reply)
        if (
            reply.status_code != 206
            or reply.headers.get("Content-Range") != f"bytes {span}/{total}"
            or reply.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError(
                "The mirror did not return the requested byte range. "
                "Use the official Hub with hf_xet enabled."
            )
        for block in reply.iter_bytes(CHUNK):
            if dst.tell() + len(block) > stop:
                raise ValueError("Oversized byte range.")
            dst.write(block)
        if dst.tell() != stop:
            raise ValueError("Incomplete byte range. Retry the command.")


def large_file(repo, revision, target, info, *, partial_dir=None, verbose=False):
    """Return False for ordinary Hub download, True after a verified ranged transfer."""
    size = info["size"]
    if size <= HTTP_LIMIT:
        return False
    from huggingface_hub import constants, get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(repo, target.name, revision=revision)
    if partial_dir is None:
        cache = target.parent / ".cache"
        if cache.is_symlink():
            raise ValueError("Linked partial cache is not supported.")
        partial_dir = cache / "huggingface"
    if partial_dir.is_symlink():
        raise ValueError("Linked partial folder is not supported.")
    part = partial_dir / (target.name + ".ranges")
    if not os.path.lexists(part):
        if not constants.HF_HUB_DISABLE_XET:
            remote = get_hf_file_metadata(url)
            if remote.commit_hash != revision or remote.size != size:
                raise ValueError(f"Unexpected metadata for {target.name}.")
            if remote.xet_file_data is not None:
                return False
        partial_dir.mkdir(parents=True, exist_ok=True)
    else:
        st = part.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > size:
            raise ValueError(f"Invalid partial file for {target.name}.")
    with part.open("r+b" if part.exists() else "xb") as dst:
        length = dst.seek(0, os.SEEK_END)
        # Retry a broken interval, even if it left a prefix of bytes on disk.
        start = length if length == size else length - length % RANGE_BYTES
        dst.truncate(start)
        dst.seek(start)
        while start < size:
            stop = min(size, start + RANGE_BYTES)
            try:
                read_part(url, start, stop, size, dst)
            except Exception:
                dst.truncate(start)
                raise
            start = stop
            if verbose and (start == size or start % (8 << 30) == 0):
                print(
                    f"{target.name}   {start / 2**30:.2f}/{size / 2**30:.2f} GiB",
                    file=sys.stderr,
                )
    if sha256(part) != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {target.name}. Use a fresh destination.")
    if os.path.lexists(target):
        raise FileExistsError(target)
    part.rename(target)
    return True
