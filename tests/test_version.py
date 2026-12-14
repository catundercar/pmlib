#!/usr/bin/env python3
"""pmlib states its version in three places (pyproject.toml, the package, what `pm rpc` answers to ping): they agree."""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pmlib  # noqa: E402
from pmlib import osutil  # noqa: E402


class Version(unittest.TestCase):
    def test_pyproject_the_package_and_the_rpc_server_agree(self):
        declared = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
        self.assertIsNotNone(declared, "pyproject.toml has no version line")
        self.assertEqual(pmlib.__version__, declared.group(1))
        self.assertEqual(osutil.VERSION, declared.group(1))


if __name__ == "__main__":
    unittest.main()
