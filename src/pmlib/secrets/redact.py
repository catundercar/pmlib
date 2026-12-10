"""Exact-value secret `Redactor` with encoding variants and cross-chunk streaming support. Layer 1.

Maintains a match set of registered secret plaintexts plus common encodings (standard/URL-safe base64,
padded and unpadded, URL-encode `%XX`/`+`, and JSON string escapes), replacing matches with
`«secret://<scope>/<NAME>»` (or a custom template such as `{handle}` for dispatch briefs).
"""
from __future__ import annotations

import base64
import json
import re
from typing import Iterable, Sequence
import urllib.parse

MIN_DERIVED_LEN = 4


def secret_variants(value: str) -> list[str]:
    """Generate exact plaintext plus common encoded variants (base64, URL-encode, JSON escape)."""
    if not isinstance(value, str) or not value:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _add(cand: str, *, derived: bool = False) -> None:
        if not cand or cand in seen:
            return
        if derived and len(cand) < MIN_DERIVED_LEN:
            return
        seen.add(cand)
        out.append(cand)

    _add(value, derived=False)

    raw_bytes = value.encode("utf-8")
    b64_std = base64.b64encode(raw_bytes).decode("ascii")
    _add(b64_std, derived=True)
    _add(b64_std.rstrip("="), derived=True)

    b64_url = base64.urlsafe_b64encode(raw_bytes).decode("ascii")
    _add(b64_url, derived=True)
    _add(b64_url.rstrip("="), derived=True)

    url_pct = urllib.parse.quote(value, safe="")
    _add(url_pct, derived=True)
    url_plus = urllib.parse.quote_plus(value)
    _add(url_plus, derived=True)

    json_utf8 = json.dumps(value, ensure_ascii=False)[1:-1]
    _add(json_utf8, derived=True)
    json_ascii = json.dumps(value, ensure_ascii=True)[1:-1]
    _add(json_ascii, derived=True)

    return out


class StreamRedactor:
    """Stateful byte-stream redactor that preserves a `max_len - 1` tail window across chunks.

    A match starting at `pos` is emitted only once `pos + max_len <= len(buf)` (or at `flush()`),
    guaranteeing that a shorter secret prefix never pre-empts a longer secret split across chunks.
    """

    def __init__(self, redactor: Redactor) -> None:
        self._redactor = redactor
        self._buf = b""

    def feed(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        max_len = self._redactor.max_bytes_len
        pattern = self._redactor._bytes_re
        if max_len <= 0 or pattern is None:
            return chunk
        data = self._buf + chunk
        keep = max_len - 1
        safe_end = len(data) - keep
        if safe_end <= 0:
            self._buf = data
            return b""
        bmap = self._redactor._bytes_map
        parts: list[bytes] = []
        pos = 0
        for match in pattern.finditer(data):
            start, end = match.span()
            if start >= safe_end:
                break
            if start > pos:
                parts.append(data[pos:start])
            parts.append(bmap[match.group(0)])
            pos = end
        if pos < safe_end:
            parts.append(data[pos:safe_end])
            self._buf = data[safe_end:]
        else:
            self._buf = data[pos:]
        return b"".join(parts)

    def flush(self) -> bytes:
        if not self._buf:
            return b""
        rem = self._buf
        self._buf = b""
        return self._redactor.redact_bytes(rem)


class Redactor:
    """Exact-value secret redactor supporting text, bytes, hit tracking, and streaming."""

    def __init__(
        self,
        pairs: Iterable[tuple[str, str]] = (),
        *,
        template: str = "«{handle}»",
        include_variants: bool = True,
    ) -> None:
        self._template = str(template)
        self._str_map: dict[str, str] = {}
        self._str_handle: dict[str, str] = {}
        self._bytes_map: dict[bytes, bytes] = {}

        for raw_handle, value in pairs:
            if not value:
                continue
            handle = str(raw_handle).strip()
            if not handle:
                continue
            replacement = self._template.format(handle=handle)
            repl_bytes = replacement.encode("utf-8")
            variants = secret_variants(value) if include_variants else [value]
            for variant in variants:
                if variant not in self._str_map:
                    self._str_map[variant] = replacement
                    self._str_handle[variant] = handle
                v_bytes = variant.encode("utf-8")
                if v_bytes not in self._bytes_map:
                    self._bytes_map[v_bytes] = repl_bytes

        if self._str_map:
            ordered_str = sorted(self._str_map.keys(), key=len, reverse=True)
            self._str_re: re.Pattern[str] | None = re.compile("|".join(re.escape(s) for s in ordered_str))
            self.max_str_len = len(ordered_str[0])
        else:
            self._str_re = None
            self.max_str_len = 0

        if self._bytes_map:
            ordered_bytes = sorted(self._bytes_map.keys(), key=len, reverse=True)
            self._bytes_re: re.Pattern[bytes] | None = re.compile(b"|".join(re.escape(b) for b in ordered_bytes))
            self.max_bytes_len = len(ordered_bytes[0])
        else:
            self._bytes_re = None
            self.max_bytes_len = 0

    @property
    def active(self) -> bool:
        return self._bytes_re is not None


    def redact_text(self, text: str) -> str:
        """Replace every matched secret (and encoding variant) in `text`."""
        if not text or self._str_re is None:
            return text
        return self._str_re.sub(lambda m: self._str_map[m.group(0)], text)

    def redact_text_with_hits(self, text: str) -> tuple[str, list[str]]:
        """Redact `text` and return `(redacted_text, matched_handles)` (handles deduplicated in order)."""
        if not text or self._str_re is None:
            return text, []
        hits: list[str] = []
        seen: set[str] = set()

        def _repl(match: re.Match[str]) -> str:
            token = match.group(0)
            handle = self._str_handle[token]
            if handle not in seen:
                seen.add(handle)
                hits.append(handle)
            return self._str_map[token]

        return self._str_re.sub(_repl, text), hits

    def scan_text(self, text: str, *, line_offset: int = 0) -> list[dict[str, object]]:
        """Find registered secret occurrences without ever returning matched plaintext."""
        if not text or self._str_re is None:
            return []
        findings: list[dict[str, object]] = []
        for match in self._str_re.finditer(text):
            start = match.start()
            line = line_offset + text.count("\n", 0, start) + 1
            last_nl = text.rfind("\n", 0, start)
            col = start - last_nl
            findings.append({
                "line": line,
                "col": col,
                "kind": "registered_secret",
                "suggested_ref": self._str_handle[match.group(0)],
            })
        return findings

    def redact_bytes(self, data: bytes) -> bytes:
        """Replace every matched secret (and encoding variant) in `data`."""
        if not data or self._bytes_re is None:
            return data
        return self._bytes_re.sub(lambda m: self._bytes_map[m.group(0)], data)

    def stream(self) -> StreamRedactor:
        """Create an independent `StreamRedactor` for one stdout or stderr pipe."""
        return StreamRedactor(self)
