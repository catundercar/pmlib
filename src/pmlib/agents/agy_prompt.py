"""Extract the user-authored body of an agy transcript request."""
import re


_AGY_REQUEST_END = re.compile(r"</USER_REQUEST>(?=\s*(?:$|<[A-Z][A-Z_0-9]*\b))")
_AGY_TRAILING_META_RE = re.compile(r"\n<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)\b.*$", re.S)


def extract_agy_user_text(content: str) -> str:
    """Unwrap a transcript request without interpreting tags quoted inside its body."""
    raw = str(content or "").strip()
    prefix, opening, body = raw.partition("<USER_REQUEST>")
    if not opening:
        return raw
    # Only the outer closing tag borders the metadata or EOF. Prefer the last such boundary
    # if the prompt itself quotes a complete wrapper.
    end = None
    for closing in _AGY_REQUEST_END.finditer(body):
        end = closing.start()
    if end is not None:
        return body[:end].strip()
    if prefix:
        return raw
    return _AGY_TRAILING_META_RE.sub("", body, count=1).strip()
