"""Connect the project's bound Discord channel to a managed seat, outside the inference process."""
from contextlib import contextmanager
import json
import re
import subprocess
import threading

from ..discord import DiscordMirror
from ..errors import PmError, Refused
from ..messaging.address import LogicalAddress
from ..messaging.envelope import Envelope, P1_USER, new_env_id
from ..messaging.principal import Principal
from ..osutil import own_group, stop_group


def channel_event(seat, channel, params):
    reg = seat.ctx.store.registration(seat.slug)
    bound = (reg or {}).get("discord") or {}
    if not seat.current(reg) or bound.get("channel_id") != channel or seat.ctx.config.get("discord") is not True:
        return
    if not isinstance(params, dict):
        return
    meta = params.get("meta") or {}
    text = params.get("content")
    if (not isinstance(meta, dict) or meta.get("chat_id") != channel or not isinstance(text, str)
            or not text.strip() or len(text) > 8192):
        return
    mid, author = meta.get("message_id"), meta.get("user_id")
    if not all(isinstance(v, str) and re.fullmatch(r"[0-9]{1,24}", v) for v in (mid, author)):
        return
    if author not in (bound.get("users") or []):
        return
    key = f"discord:{channel}:{mid}"
    now = seat.queue.now_ms()
    env = Envelope(env_id=new_env_id(now), idempotency_key=key, schema_version=1, created_ms=now,
                   kind="chat.message", sender=Principal.user(seat.slug, actor_id="discord:" + author,
                                                             credential_id="discord:" + channel),
                   recipient=LogicalAddress.pm(seat.slug), project=seat.slug, cause={"kind": "discord_channel"},
                   priority=P1_USER, body={"text": text, "msg_id": key}, require_reply=True)
    log = seat.ctx.home.project(seat.slug).conversation
    item, _ = seat.mailbox.enqueue(env, endpoint_epoch=seat.epoch,
                                   meta={"event_floor": log.stat().st_size if log.exists() else 0})
    seat.ctx.store.append_event(seat.slug, {"type": "user", "at": seat.ctx.clock.now_sec(), "text": text,
                                           "msg_id": key, "event_key": key, "source": "discord"},
                                dedup_since=item.meta["event_floor"], timeout=0.45)


@contextmanager
def connected_channel(seat, channel, repo):
    if not channel or seat.ctx.env.get("PM_NO_DISCORD"):
        yield
        return
    mirror = DiscordMirror(seat.ctx)
    bound = (seat.ctx.store.registration(seat.slug) or {}).get("discord") or {}
    if not mirror.is_on() or bound.get("channel_id") != channel or not re.fullmatch(r"[0-9]{1,24}", channel):
        raise Refused("discord_channel_not_bound")
    # Use the installed official server and the project's channel state. The model never gets its MCP tools.
    plugin = mirror.plugin_root()
    command = ["bun", "run", "--cwd", str(plugin), "--shell=bun", "--silent", "start"]
    env = {k: seat.ctx.env[k] for k in ("PATH", "HOME", "USERPROFILE", "SystemRoot", "TMPDIR") if k in seat.ctx.env}
    env["DISCORD_STATE_DIR"] = str(mirror.state_dir(repo))
    with subprocess.Popen(command, cwd=plugin, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8", **own_group()) as proc:
        def send(packet):
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", **packet}) + "\n")
            proc.stdin.flush()

        def receive():
            try:
                for line in proc.stdout:
                    packet = json.loads(line)
                    if not isinstance(packet, dict):
                        continue
                    if packet.get("id") == 1:
                        result = packet.get("result")
                        if not isinstance(result, dict):
                            return
                        features = (result.get("capabilities") or {}).get("experimental") or {}
                        if "claude/channel" not in features:
                            return
                        send({"method": "notifications/initialized"})
                        ready.set()
                        handshake.set()
                    elif ready.is_set() and packet.get("method") == "notifications/claude/channel":
                        channel_event(seat, channel, packet.get("params") or {})
            except (ValueError, OSError, PmError):
                pass
            finally:
                handshake.set()
                if not closing.is_set():
                    mirror.log("foreground channel disconnected; reconnect the bound channel")

        def reply(envelope, result):
            reg = seat.ctx.store.registration(seat.slug)
            if (envelope.sender.credential_id == "discord:" + channel and seat.current(reg)
                    and (reg.get("discord") or {}).get("channel_id") == channel
                    and envelope.sender.actor_id.removeprefix("discord:") in (reg["discord"].get("users") or [])):
                text = result.get("text") or (str(result.get("operation_id")) + " · " + str(result.get("state")))
                threading.Thread(target=mirror.mirror, args=(reg, text), daemon=True).start()

        closing, ready, handshake = threading.Event(), threading.Event(), threading.Event()
        thread = threading.Thread(target=receive, daemon=True)
        try:
            send({"id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05",
                  "capabilities": {}, "clientInfo": {"name": "foreground", "version": "1"}}})
            thread.start()
            if not handshake.wait(5) or not ready.is_set():
                raise Refused("discord_channel_handshake_failed")
            seat.on_reply = reply
            yield
        finally:
            closing.set()
            seat.on_reply = None
            stop_group(proc)
            if thread.is_alive():
                thread.join(timeout=1)
