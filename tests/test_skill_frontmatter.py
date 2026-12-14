#!/usr/bin/env python3
"""The bundled SKILL.md must open with front matter that a strict YAML parser accepts.

An agent whose loader parses the front matter strictly does not load a skill whose front matter is not valid
YAML. pmlib 0.1.0 shipped `description: PM (project coordinator) skill: coordinate ...`: a plain value with `: `
inside it, which YAML reads as a second mapping on the same line.

Python's standard library has no YAML parser, so this accepts only a small, unambiguous subset: top-level
`key: value` lines whose value is single-quoted, double-quoted (JSON string rules), a block scalar (`>` or
`|` with indented lines under it), or a plain value with nothing in it that YAML reads as syntax. Whatever
passes here is valid YAML with the obvious meaning; anything else fails and should be quoted.

    python3 tests/run_checks.py
"""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("name", "description")
KEY_LINE = re.compile(r"^([A-Za-z0-9_-]+):(?:[ ](.*))?$")
BLOCK_HEADER = re.compile(r"^[>|][+-]?$")
# Characters that start a YAML indicator, a flow collection, a block scalar, an anchor, a tag or a quote.
PLAIN_START = set("[]{}>|*&!%@`#,?-:'\"")


def scalar(raw, where):
    """The string a strict parser reads for this value, or ValueError when it would not read one."""
    if raw.startswith("'"):
        body = raw[1:-1]
        if len(raw) < 2 or not raw.endswith("'") or "'" in body.replace("''", ""):
            raise ValueError(f"{where}: single-quoted value is not closed, or has a quote inside that is not doubled")
        return body.replace("''", "'")
    if raw.startswith('"'):
        try:
            value = json.loads(raw)
        except ValueError:
            raise ValueError(f"{where}: double-quoted value is not closed or has a bad escape") from None
        if not isinstance(value, str):
            raise ValueError(f"{where}: double-quoted value is not a string")
        return value
    if raw and (raw[0] in PLAIN_START or ": " in raw or " #" in raw or raw.endswith(":") or "\t" in raw):
        raise ValueError(f"{where}: unquoted value has YAML syntax in it (`: `, ` #` or a leading indicator); quote it")
    return raw


def front_matter(text):
    """The front matter of a SKILL.md as a dict of strings, or ValueError saying what a strict parser rejects."""
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        raise ValueError("no front matter block at the top of the file")
    try:
        end = lines.index("---", 1)
    except ValueError:
        raise ValueError("the front matter block is never closed") from None
    found = {}
    at = 1
    while at < end:
        line, number = lines[at], at + 1
        at += 1
        if not line.strip():
            continue
        match = KEY_LINE.match(line)
        if not match:
            raise ValueError(f"line {number}: not a top-level `key: value` line")
        key, raw = match.group(1), (match.group(2) or "").strip()
        if key in found:
            raise ValueError(f"line {number}: `{key}` appears twice")
        if BLOCK_HEADER.match(raw):
            start = at
            while at < end and (not lines[at].strip() or lines[at].startswith(" ")):
                at += 1
            found[key] = block(lines[start:at], f"line {number} (`{key}`)")
        else:
            found[key] = scalar(raw, f"line {number} (`{key}`)")
    return found


def block(body, where):
    """The text of a block scalar's indented lines (joined with spaces: enough to tell it is not empty)."""
    filled = [line for line in body if line.strip()]
    if not filled:
        return ""
    indent = len(filled[0]) - len(filled[0].lstrip(" "))
    for line in filled:
        if line[:indent].strip(" ") or line[indent:indent + 1] == "\t":
            raise ValueError(f"{where}: a line of the block is indented less than its first line, or with a tab")
    return " ".join(line.strip() for line in filled)


def skill_files():
    return sorted(ROOT.glob("src/pmlib/**/SKILL.md"))


class BundledSkills(unittest.TestCase):
    def test_the_pm_skill_is_among_the_files_checked(self):
        self.assertIn(ROOT / "src/pmlib/skill_data/SKILL.md", skill_files())

    def test_every_bundled_skill_has_front_matter_a_strict_parser_loads(self):
        for path in skill_files():
            with self.subTest(skill=str(path.relative_to(ROOT))):
                try:
                    data = front_matter(path.read_text(encoding="utf-8"))
                except ValueError as err:
                    self.fail(str(err))
                for key in REQUIRED:
                    self.assertTrue(data.get(key, "").strip(), f"`{key}` is missing or empty")


class Parser(unittest.TestCase):
    def test_rejects_the_description_0_1_0_shipped(self):
        text = "---\nname: pm\ndescription: PM (project coordinator) skill: coordinate coding agents\n---\n\n# PM\n"
        with self.assertRaisesRegex(ValueError, r"line 3 \(`description`\).*quote it"):
            front_matter(text)

    def test_reads_single_quoted_values_with_doubled_quotes(self):
        text = "---\nname: pm\ndescription: 'PM skill: review another session''s \"handoff\" branch'\n---\n"
        self.assertEqual(front_matter(text)["description"], 'PM skill: review another session\'s "handoff" branch')

    def test_reads_double_quoted_values(self):
        text = '---\nname: pm\ndescription: "PM skill: say \\"go\\""\n---\n'
        self.assertEqual(front_matter(text)["description"], 'PM skill: say "go"')

    def test_reads_block_scalars(self):
        text = "---\nname: pm\ndescription: >-\n  PM skill: first line\n  TRIGGER: second line\n---\n"
        self.assertEqual(front_matter(text), {"name": "pm", "description": "PM skill: first line TRIGGER: second line"})

    def test_reads_plain_values_without_yaml_syntax(self):
        self.assertEqual(front_matter("---\nname: ui-design-research\n---\n"), {"name": "ui-design-research"})

    def test_rejects_what_a_strict_parser_rejects_or_reads_as_something_else(self):
        cases = {
            "no block": "# PM\n",
            "never closed": "---\nname: pm\n",
            "comment in value": "---\nname: pm #1\n---\n",
            "flow collection": "---\nname: [pm]\n---\n",
            "open single quote": "---\nname: 'pm\n---\n",
            "bare quote inside": "---\nname: 'it's pm'\n---\n",
            "open double quote": '---\nname: "pm\n---\n',
            "nested mapping": "---\nmeta:\n  name: pm\n---\n",
            "block line indented less": "---\ndescription: >-\n    first\n  second\n---\n",
            "block line not indented": "---\ndescription: >-\nfirst\n---\n",
            "duplicate key": "---\nname: pm\nname: pm\n---\n",
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    front_matter(text)


if __name__ == "__main__":
    unittest.main()
