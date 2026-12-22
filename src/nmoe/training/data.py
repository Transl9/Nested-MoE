"""Read local, user-owned image questions. Never contact a dataset service."""

import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from ..provenance import digest


def _image(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError("Use relative local image names.")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Images must be inside the JSONL directory.")
    file = (root / path).resolve(strict=True)
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError("Images must be regular files inside the JSONL directory.")
    return file.read_bytes()


def labels(question):
    """Bind letter answers to explicit alternatives, never the model's reply."""
    matches = re.findall(r"(?<!\w)(?:\(([A-D])\)|([A-D])[.):、])(?=\s|\w)", question)
    found = sorted({a or b for a, b in matches})
    return found if len(found) >= 2 else []


def parse(line, calibration):
    obj = json.loads(line)
    allowed = {"question", "images", "response" if calibration else "reference"}
    if not isinstance(obj, dict) or set(obj) - allowed:
        raise ValueError(f"Expected a JSON object with fields {sorted(allowed)}.")
    question = obj.get("question")
    images = obj.get("images")
    if not isinstance(question, str) or not question.replace("<image>", "").strip():
        raise ValueError("Provide a nonempty question.")
    if not isinstance(images, list) or not images or len(images) != question.count("<image>"):
        raise ValueError("Supply one local image for each <image> marker, in order.")
    if any(token in question for token in ("<think>", "</think>", "<|", "<｜")):
        raise ValueError("Remove model-specific control tokens from the question.")
    key = "response" if calibration else "reference"
    value = obj.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"Expected a nonempty {key} string.")
    if calibration and value is None:
        raise ValueError("Separate calibration rows require a response continuation.")
    return obj


def rows(path, limit, *, calibration=False, rank=0, size=1, decode=False):
    path = Path(path).expanduser().resolve(strict=True)
    count = 0
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            if limit is not None and count >= limit:
                break
            index = count
            count += 1
            if index % size != rank:
                continue
            try:
                obj = parse(line, calibration)
                raw = [_image(path.parent, name) for name in obj["images"]]
                fingerprint = digest([obj, [sha256(blob).hexdigest() for blob in raw]])
                if not decode:
                    yield fingerprint
                    continue
                images = []
                for blob in raw:
                    with Image.open(BytesIO(blob)) as image:
                        images.append(ImageOps.exif_transpose(image).convert("RGB"))
                options = labels(obj["question"])
                yield (
                    index,
                    fingerprint,
                    {
                        "id": f"sample-{index:06d}",
                        "question": obj["question"],
                        "images": images,
                        "response": obj.get("response"),
                        "reference": obj.get("reference"),
                        "reference_status": "matched"
                        if obj.get("reference") is not None
                        else "no_qualified_reference",
                        "explicit_options_present": bool(options),
                        "explicit_option_labels": options,
                    },
                )
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"{path.name}, line {number}: {exc}") from exc
    if not count or (not calibration and limit is not None and limit > count):
        raise ValueError(
            f"Expected at least {limit or 1} examples in {path.name}, found {count}."
        )


def describe(path, limit, *, calibration=False):
    marks = list(rows(path, limit, calibration=calibration))
    return {"count": len(marks), "sha256": digest(marks)}
