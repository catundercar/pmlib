"""A raw-mode agent whose terminal was left cooked gets raw mode back before anything is typed into it.

Seen on dev 2026-12-08: a seat restart stopped the old Claude Code late; its exit restored the cooked termios
over the new Claude's raw mode, so Enter became a newline and every prompt sat in the input box
("submitted prompt did not start turn" x7). These tests drive a real pseudo-terminal."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import select
import subprocess
import sys
import termios
import time
import unittest

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib import osutil  # noqa: E402
from pmlib.messaging.address import Endpoint  # noqa: E402
from pmlib.messaging.transports.local_hc import LocalHcTransport  # noqa: E402


def _foreground_child(slave_path: str) -> subprocess.Popen:
    """A process in its own session whose controlling terminal is `slave_path` and which owns its foreground."""
    def preexec() -> None:
        os.setsid()
        fd = os.open(slave_path, os.O_RDWR)
        fcntl.ioctl(fd, termios.TIOCSCTTY, 0)
        for target in (0, 1, 2):
            os.dup2(fd, target)
        if fd > 2:
            os.close(fd)

    return subprocess.Popen(["sleep", "30"], preexec_fn=preexec, close_fds=True)


def _drain(master: int) -> bytes:
    out = b""
    while select.select([master], [], [], 0.2)[0]:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        out += chunk
    return out


@unittest.skipIf(osutil.WINDOWS, "POSIX terminals only")
class HealCookedAgentTty(unittest.TestCase):
    def setUp(self) -> None:
        self.master, slave = os.openpty()
        self.slave_path = os.ttyname(slave)
        os.close(slave)
        self.child = _foreground_child(self.slave_path)
        self.addCleanup(self._cleanup)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not osutil._owns_tty_foreground(self.child.pid):
            time.sleep(0.02)

    def _cleanup(self) -> None:
        self.child.kill()
        self.child.wait(timeout=5)
        os.close(self.master)

    def _lflag(self) -> int:
        fd = os.open(self.slave_path, os.O_RDWR | os.O_NOCTTY)
        try:
            return termios.tcgetattr(fd)[3]
        finally:
            os.close(fd)

    def test_cooked_terminal_of_the_foreground_agent_goes_back_to_raw(self) -> None:
        self.assertTrue(self._lflag() & termios.ICANON, "a fresh pty starts cooked")
        self.assertEqual(osutil.pid_tty_path(self.child.pid), self.slave_path)

        self.assertEqual(osutil.heal_cooked_agent_tty(self.child.pid), "healed")

        fd = os.open(self.slave_path, os.O_RDWR | os.O_NOCTTY)
        try:
            iflag, _oflag, _cflag, lflag = termios.tcgetattr(fd)[:4]
        finally:
            os.close(fd)
        self.assertFalse(lflag & (termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN))
        self.assertFalse(iflag & (termios.ICRNL | termios.IXON))
        self.assertIn(b"\x1b[?2004h", _drain(self.master), "bracketed paste is switched back on")

        self.assertEqual(osutil.heal_cooked_agent_tty(self.child.pid), "", "a raw terminal is left alone")

    def test_a_process_not_in_the_foreground_never_changes_the_terminal(self) -> None:
        other = subprocess.Popen(["sleep", "30"], start_new_session=True)
        self.addCleanup(lambda: (other.kill(), other.wait(timeout=5)))
        self.assertEqual(osutil.heal_cooked_agent_tty(other.pid, tty=self.slave_path), "")
        self.assertTrue(self._lflag() & termios.ICANON)

    def test_no_terminal_no_action(self) -> None:
        self.assertEqual(osutil.heal_cooked_agent_tty(0), "")
        self.assertEqual(osutil.heal_cooked_agent_tty(os.getpid(), tty="/dev/does-not-exist"), "")


class TransportHealGate(unittest.TestCase):
    """`LocalHcTransport.heal_tty` only reaches for a terminal that is local, live and fronted by a settled Claude."""

    def setUp(self) -> None:
        self.calls: list[int] = []
        self.transport = LocalHcTransport(ctx=None)  # type: ignore[arg-type]

    def _heal(self, info, endpoint=None) -> str:
        ep = endpoint or Endpoint(runtime="hc", terminal="t15d")

        def healer(pid: int) -> str:
            self.calls.append(pid)
            return "healed"

        return self.transport.heal_tty(ep, info, healer=healer)

    @staticmethod
    def _info(name="claude", state="idle", pid=39216):
        return {"state": "live", "status": {"app": "claude-code", "state": state},
                "foreground": {"name": name, "argv": [name, "--resume", "x"], "pid": pid}}

    def test_settled_claude_foreground_is_checked(self) -> None:
        self.assertEqual(self._heal(self._info()), "healed")
        self.assertEqual(self.calls, [39216])

    def test_everything_else_is_left_alone(self) -> None:
        cases = [
            self._info(name="zsh"),          # a shell in front (agent exited, or a user command)
            self._info(name="agy"),          # not a known raw-mode Claude foreground
            self._info(state=""),            # still starting: cooked until its UI enables raw mode
            self._info(pid=0),
            {**self._info(), "state": "exited"},
            {"error": {"kind": "not_found"}},
        ]
        for info in cases:
            self.assertEqual(self._heal(info), "")
        self.assertEqual(self._heal(self._info(), Endpoint(runtime="hc", machine="dev", terminal="t15d")), "",
                         "another machine's terminal is not this process's to touch")
        self.assertEqual(self.calls, [])

    def test_a_failing_probe_never_blocks_delivery(self) -> None:
        def boom(pid: int) -> str:
            raise OSError("gone")

        out = self.transport.heal_tty(Endpoint(runtime="hc", terminal="t1"), self._info(), healer=boom)
        self.assertEqual(out, "error:OSError")


if __name__ == "__main__":
    unittest.main()
