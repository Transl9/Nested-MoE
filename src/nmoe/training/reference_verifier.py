"""Qwen4 final-span verifier. Match a supported dataset reference."""

import re
from fractions import Fraction

VERSION = "final-reference-v2"


def boxes(text):
    out = []
    for m in re.finditer(r"\\boxed\{", text):
        depth = 1
        end = m.end()
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth:
            raise ValueError("unbalanced_box")
        out.append((m.start(), end, text[m.end() : end - 1]))
    return out


def canonical(text, family):
    if not isinstance(text, str):
        return None
    text = text.strip()
    while len(text) > 1 and text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    try:
        found = boxes(text)
    except ValueError:
        return None
    if found and len(found) == 1 and found[0][:2] == (0, len(text)):
        text = found[0][2].strip()
    if family == "mcq":
        return text.upper() if re.fullmatch("[A-Da-d]", text) else None
    frac = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", text)
    if frac:
        try:
            return str(Fraction(int((frac[1] or "+") + "1") * int(frac[2]), int(frac[3])))
        except ZeroDivisionError:
            return None
    if family == "scalar" and (
        re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text)
        or re.fullmatch(r"[+-]?\d+/\d+", text)
    ):
        try:
            return str(Fraction(text))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def verifier_metadata(row):
    """Adapt a local row to the Qwen4 final-answer checker."""
    available = row["reference_status"] == "matched"
    if row["reference_status"] not in {"matched", "no_qualified_reference"} or available != (
        row["reference"] is not None
    ):
        raise ValueError("Inconsistent reference status.")
    return {
        "reference_available": available,
        "reference_text": row["reference"],
        "explicit_options_present": row["explicit_options_present"],
        "explicit_option_labels": row["explicit_option_labels"],
    }


def reference(meta):
    if not meta["reference_available"]:
        return None, None, "missing_reference"
    value = canonical(meta["reference_text"], "mcq")
    if value is not None:
        if not meta["explicit_options_present"] or value not in meta["explicit_option_labels"]:
            return None, None, "unbound_text_options"
        return "mcq", value, "supported"
    value = canonical(meta["reference_text"], "scalar")
    return (
        ("scalar", value, "supported")
        if value is not None
        else (None, None, "unsupported_reference")
    )


def _clean(text):
    return text.strip().replace("**", "").replace("__", "")


def _presentation(s):
    s = _clean(s)
    s = re.sub(r"[.!。]\s*$", "", s).strip()
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left) : -len(right)].strip()
    for cmd in ("boldsymbol", "mathbf", "mathrm", "text"):
        m = re.fullmatch(r"\\" + cmd + r"\{([^{}]+)\}", s)
        if m:
            s = m[1].strip()
    return s


def _output_value(text, family):
    s = _presentation(text)
    value = canonical(s, family)
    if value is not None:
        return value
    if family != "mcq":
        return None
    # Bare letters cannot absorb arbitrary ordinary sentences. A description
    # needs punctuation, a parenthesized label, or an explicit option identifier.
    m = re.match(
        r"^(?:(?:option|choice)\s+([A-Da-d])\b[.)]?|\(([A-Da-d])\)|([A-Da-d])[.)]|([A-Da-d])(?=\s*\())\s*(.*)$",
        s,
        re.IGNORECASE,
    )
    if not m:
        return None
    label = next(x for x in m.groups()[:4] if x)
    rest = m[5].strip()
    r = rest.lstrip("([,; ")
    if re.match(r"(?i)^(?:(?:is|was|would\s+be)\s+)?(?:not|incorrect|wrong|false)\b", r):
        return None
    if re.match(r"(?i)^(?:or|and(?:/or)?|but)\b|^/", r) or re.match(
        r"^[,;/]\s*[A-D]\b", rest, re.IGNORECASE
    ):
        return None
    return label.upper()


def _answer_span(clean, start, limit):
    tail = clean[start:limit].lstrip(" \t\r\n:=")
    # Preserve the complete display block after headings, not the '$$' opener.
    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)")):
        if tail.startswith(left):
            end = tail.find(right, len(left))
            return tail if end < 0 else tail[: end + len(right)]
    return tail.split("\n", 1)[0].strip()


def _ambiguous_box_context(text, bs):
    return bool(
        re.search(r"(?i)\b(?:not|neither|either|or|and|but)\b", text[: bs[0][0]])
        or re.search(r"(?i)\b(?:or|and|but)\s+(?:option\s+)?(?:[A-D]\b|[+\-]?\d)", text)
    )


def _terminal_scalar_values(text):
    vals = []
    # Only explicit final result clauses or simple-variable equations; never
    # select a last number out of general prose, units or a conditional.
    for part in re.split(r"\n|(?<=[.!?])\s+(?=[A-Z])", text):
        part = part.strip()
        if not part or re.search(r"(?i)\b(?:if|unless|assuming)\b|\?", part):
            continue
        m = re.fullmatch(r"(?is)(?:total|result)\s*:\s*(.+)", part)
        if not m:
            m = re.fullmatch(
                r"(?is)(?:(?:thus|therefore|hence|so)[,:]?\s+|the\s+).+?\s+(?:is|equals)\s+(.+)",
                part,
            )
        if not m:
            m = re.fullmatch(r"(?s)[A-Za-z][A-Za-z0-9_]*\s*=\s*(.+)", part)
        if m:
            tail = m[1]
            if re.match(r"(?i)^not\b", tail) or re.search(
                r"(?i)\b(?:or|and|but)\s+[+\-]?\d", tail
            ):
                return [], True
            v = _output_value(tail, "scalar")
            if v is not None:
                vals.append(v)
    return vals, False


def parse_final(text, family):
    clean = _clean(text)
    try:
        boxes(clean)
    except ValueError:
        return None, "unbalanced_box"
    declaration = re.compile(
        r"(?i)\b(?:the\s+)?(?:(?:final|correct)\s+)?answer\s*(?::|=|\bis\b\s*:?|(?=\s+(?:\(?[A-Da-d](?:[.)]|\s|$)|[+\-]?\d)))\s*"
    )
    matches = list(declaration.finditer(clean))
    heading = re.compile(
        r"(?im)^[ \t#✅>*-]*(?:(?:final|correct)[ \t]+)?answer[ \t]*:?[ \t]*(?=\n|$)"
    )
    for m in heading.finditer(clean):
        if not any(m.start() <= x.start() <= m.end() for x in matches):
            matches.append(m)
    matches.sort(key=lambda m: m.start())
    declared = []
    for i, m in enumerate(matches):
        tail = _answer_span(
            clean, m.end(), matches[i + 1].start() if i + 1 < len(matches) else len(clean)
        )
        if not tail and i + 1 < len(matches):
            continue  # structural heading before next explicit declaration
        bs = boxes(tail)
        if bs:
            if _ambiguous_box_context(tail, bs):
                return None, "ambiguous_final"
            vals = [_output_value(x[2], family) for x in bs]
            if family == "mcq" and any(v is None for v in vals):
                labels = re.findall(r"(?i)\b(?:option|choice)\s+([A-D])\b", tail)
                vals = [x.upper() for x in labels] if labels else vals
            if any(v is None for v in vals):
                return None, "unparseable_final"
            declared.extend(vals)
        else:
            value = _output_value(tail, family)
            if value is None:
                return None, "unparseable_final"
            declared.append(value)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
    terminal = paragraphs[-1] if paragraphs else ""
    terminal_values = []
    bs = boxes(terminal)
    if bs:
        if _ambiguous_box_context(terminal, bs):
            return None, "ambiguous_final"
        vals = [_output_value(x[2], family) for x in bs]
        if not declared and any(v is None for v in vals):
            return None, "unparseable_final"
        terminal_values.extend(v for v in vals if v is not None)
    else:
        value = _output_value(terminal, family)
        if value is not None:
            terminal_values.append(value)
    if family == "mcq":
        if re.search(
            r"(?i)\b(?:option|choice)\s+\(?[A-D]\)?[.)]?\s+(?:(?:is|was)\s+)?(?:not|incorrect|wrong|false|or|and)\b",
            terminal,
        ):
            return None, "ambiguous_final"
        labels = re.findall(r"(?i)\b(?:option|choice)\s+\(?([A-D])\)?\b", terminal)
        terminal_values.extend(x.upper() for x in labels)
        reverse = re.fullmatch(
            r"(?i)(?:(?:thus|therefore|hence|so)[,:]?\s+)?([A-D])\s+is\s+the\s+(?:(?:correct|final)\s+)?answer[.!]?",
            terminal,
        )
        if reverse:
            terminal_values.append(reverse[1].upper())
    else:
        vals, bad = _terminal_scalar_values(terminal)
        if bad:
            return None, "ambiguous_final"
        terminal_values.extend(vals)
    values = declared + terminal_values
    if not values:
        return None, "unparseable_final"
    if len(set(values)) != 1:
        return None, "conflicting_finals"
    return values[0], "parsed"


def score(ids, finish, meta, decode, *, controls=None):
    """Check native tokens without mapping unrelated vocabulary items to control IDs."""
    stops, close, forbidden = (
        controls
        if controls is not None
        else ((248044, 248046), 248069, (248044, 248045, 248046, 248068, 248069))
    )
    family, gold, support = reference(meta)
    base = {
        "version": VERSION,
        "reference_status": support,
        "reference_family": family,
        "reference_canonical": gold,
        "reward": 0.0,
        "semantic_correctness_claim": False,
    }
    if support != "supported":
        return dict(base, status="abstain_" + support, parsed=None)
    if finish != "stop":
        return dict(base, status="generation_" + finish, parsed=None)
    ids = list(ids)
    while ids and ids[-1] in stops:
        ids.pop()
    if ids.count(close) != 1:
        return dict(base, status="invalid_native_final_boundary", parsed=None)
    final = ids[ids.index(close) + 1 :]
    if any(t in forbidden for t in final):
        return dict(base, status="invalid_final_control_tokens", parsed=None)
    value, status = parse_final(decode(final), family)
    if value is None:
        return dict(base, status=status, parsed=None)
    return dict(
        base,
        status="reference_match" if value == gold else "reference_mismatch",
        parsed=value,
        reward=float(value == gold),
    )
