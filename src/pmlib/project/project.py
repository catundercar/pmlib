"""Projects and their coordinators as the ledger home registers them (`pms/<slug>.json`): `Coordinator`, `Project`,
`ProjectRegistry`, plus legacy module-level wrappers. Layer 2.

Whether a seated PM's seat process still runs is injected via `ctx.seat_alive` (or `ProjectRegistry(..., seat_alive=)`),
eliminating module-level callback globals.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from ..context import Context
from ..home import project_slug
from ..store import SLUG_RE, StoreError, _clone_json, project_folders, registration_slug, valid_slug
from .turn_reducer import Endpoint, record_endpoint


PROJECT_NAME_MAX_LEN = 80


def _every_seat_alive(repo: Any, rec: Any, term: Any = None) -> bool:
    return True


def _extract_herdr_space(term_info: Any) -> str:
    """Read `herdr.space` label from a `TerminalInfo` or raw `hc get` dict."""
    if term_info is None:
        return ""
    if hasattr(term_info, "label") and callable(term_info.label):
        return str(term_info.label("herdr.space") or "").strip()
    if isinstance(term_info, Mapping):
        labels = term_info.get("labels")
        if isinstance(labels, Mapping):
            return str(labels.get("herdr.space") or "").strip()
    return ""


def backfill_space_id(
    ctx: Context,
    slug: str,
    rec: Mapping[str, Any] | None,
    term_info: Any,
    *,
    overwrite: bool = False,
) -> str:
    """Lazily backfill `space_id` into `pms/<slug>.json` from a live PM terminal's `herdr.space` label."""
    existing = str(rec.get("space_id") or "").strip() if isinstance(rec, Mapping) else ""
    if existing and not overwrite:
        return existing
    sp_id = _extract_herdr_space(term_info)
    if not sp_id or not valid_slug(slug):
        return existing
    with contextlib.suppress(OSError, StoreError):
        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            if cur.get("space_id") and not overwrite:
                return None
            if cur.get("space_id") == sp_id:
                return None
            cur["space_id"] = sp_id
            return cur

        ctx.store.change_registration(slug, _apply)
    return sp_id


def pm_name(repo: str | Path) -> str:
    return f"pm-{project_slug(repo)}"


def project_display_name(rec: Mapping[str, Any] | None, repo: str | Path | None = None) -> str:
    """User-facing project name: display_name -> space_name -> project -> repo folder name -> slug -> pm name."""
    if isinstance(rec, Mapping):
        for key in ("display_name", "space_name", "project"):
            val = str(rec.get(key) or "").strip()
            if val:
                return val
        raw_repo = str(rec.get("repo") or "").strip()
        if raw_repo:
            return Path(raw_repo).name
        raw_slug = str(rec.get("slug") or "").strip()
        if raw_slug:
            return raw_slug
        raw_name = str(rec.get("name") or "").strip()
        if raw_name:
            return raw_name[3:] if raw_name.startswith("pm-") else raw_name
    if repo:
        return Path(str(repo)).name
    return ""


def validate_project_display_name(raw: Any, *, tr: Callable[[str, str], str] | None = None) -> str:
    """Validate and normalize a user-specified project display name."""
    _tr = tr or (lambda en, _zh: en)
    name = str(raw or "").strip()
    if not name:
        raise ValueError(_tr("project name cannot be empty", "项目名称不能为空"))
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError(_tr(
            "project name cannot contain line breaks or control characters",
            "项目名称不能包含换行或控制字符",
        ))
    if len(name) > PROJECT_NAME_MAX_LEN:
        raise ValueError(_tr(
            f"project name is too long (max {PROJECT_NAME_MAX_LEN} characters)",
            f"项目名称过长（最多 {PROJECT_NAME_MAX_LEN} 个字符）",
        ))
    return name


def in_scope(repo: str | Path | None, scope: str | Path) -> bool:
    """repo is the folder scope or one under it. Not a sibling that only starts with its name (dudu-old)."""
    if not repo:
        return False
    return Path(repo).resolve().is_relative_to(Path(scope).resolve())


class Coordinator:
    """Dict-preserving view over a project's manager registration (`pms/<slug>.json`)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    @property
    def raw(self) -> dict[str, Any]:
        return self._data

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    @property
    def name(self) -> str:
        return str(self._data.get("name") or "")

    @property
    def slug(self) -> str:
        return registration_slug(self._data)

    @property
    def space_id(self) -> str:
        return str(self._data.get("space_id") or "")

    @property
    def folders(self) -> list[dict[str, Any]]:
        return project_folders(self._data)

    @property
    def project(self) -> str:
        return str(self._data.get("project") or "")

    @property
    def display_name(self) -> str:
        return project_display_name(self._data)

    @property
    def repo(self) -> str:
        return str(self._data.get("repo") or "")

    @property
    def runtime(self) -> str:
        return str(self._data.get("runtime") or "")

    @property
    def terminal(self) -> str:
        return str(self._data.get("terminal") or "")

    @property
    def pane(self) -> str:
        return str(self._data.get("pane") or "")

    @property
    def agent(self) -> str:
        return str(self._data.get("agent") or "")

    @property
    def archived(self) -> bool:
        return bool(self._data.get("archived"))

    @property
    def previous(self) -> dict[str, Any]:
        prev = self._data.get("previous")
        return prev if isinstance(prev, dict) else {}

    @property
    def panes(self) -> set[str]:
        return {p for p in (self._data.get("pane"), self.previous.get("pane")) if p}

    @property
    def is_app_pm(self) -> bool:
        return bool(self.runtime == "hc" and self.terminal and not self.archived)

    @property
    def endpoint(self) -> Endpoint | None:
        return record_endpoint(self._data)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Coordinator):
            return self._data == other._data
        return NotImplemented

    def __repr__(self) -> str:
        return f"Coordinator(name={self.name!r}, runtime={self.runtime!r}, pane={self.pane!r})"


class Project:
    """Project metadata view paired with its `Coordinator` registration over `pms/<slug>.json`."""

    def __init__(self, slug: str, data: dict[str, Any]) -> None:
        self.slug = slug
        self._data = data
        self.coordinator = Coordinator(data)

    @property
    def raw(self) -> dict[str, Any]:
        return self._data

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    @property
    def name(self) -> str:
        return str(self._data.get("project") or self.slug)

    @property
    def display_name(self) -> str:
        return project_display_name(self._data) or self.slug

    @property
    def repo(self) -> str:
        return str(self._data.get("repo") or "")

    @property
    def space_id(self) -> str:
        return str(self._data.get("space_id") or "")

    @property
    def folders(self) -> list[dict[str, Any]]:
        return project_folders(self._data)

    @property
    def archived(self) -> bool:
        return bool(self._data.get("archived"))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Project):
            return self.slug == other.slug and self._data == other._data
        return NotImplemented

    def __repr__(self) -> str:
        return f"Project(slug={self.slug!r}, repo={self.repo!r})"


class ProjectRegistry:
    """Domain registry for projects and their live managers over an explicit `Context`."""

    def __init__(
        self,
        ctx: Context,
        *,
        seat_alive: Callable[..., bool] | None = None,
        _hc_pm_fn: Callable[[Any], dict[str, Any] | None] | None = None,
        _pm_record_fn: Callable[[Any], dict[str, Any] | None] | None = None,
    ) -> None:
        self.ctx = ctx
        self._seat_alive = seat_alive if seat_alive is not None else (ctx.seat_alive or _every_seat_alive)
        self._hc_pm_fn = _hc_pm_fn
        self._pm_record_fn = _pm_record_fn
        self.last_hc_raw: dict[str, dict[str, Any]] = {}

    def seat_says_alive(self, repo: Any, rec: Any, term: Any = None) -> bool:
        """What the injected seat check says of a seated PM's registration."""
        return bool(self._seat_alive(repo, rec, term))

    def _best_folder_match(
        self,
        path: str | Path,
        *,
        active_only: bool = False,
        exact_only: bool = False,
    ) -> tuple[dict[str, Any], str] | None:
        """Find `(registration, matched_folder_path)` owning `path` by real folder paths (exact, then deepest nested),
        preferring active registrations over archived ones. Never falls back to basename slug guesses."""
        if not path:
            return None
        try:
            resolved_root = str(Path(path).resolve())
        except OSError:
            resolved_root = str(path)
        archived_exact: tuple[dict[str, Any], str] | None = None
        nested: list[tuple[dict[str, Any], str]] = []
        for _stem, dslug, is_arch, fps, rec in self.ctx.store._reg_folder_index_full():
            if active_only and is_arch:
                continue
            for fp in fps:
                if fp == resolved_root:
                    if not is_arch:
                        return _clone_json(rec), fp
                    if archived_exact is None:
                        archived_exact = (rec, fp)
                elif not exact_only and (
                    resolved_root.startswith(fp + "/") or resolved_root.startswith(fp + os.sep)
                ):
                    nested.append((rec, fp))
            if not fps and dslug:
                with contextlib.suppress(OSError):
                    pdir = str(self.ctx.home.project(dslug).root.resolve())
                    if pdir == resolved_root:
                        if not is_arch:
                            return _clone_json(rec), pdir
                        if archived_exact is None:
                            archived_exact = (rec, pdir)
        if archived_exact is not None:
            return _clone_json(archived_exact[0]), archived_exact[1]
        if nested:
            best_rec, best_fp = min(nested, key=lambda item: (bool(item[0].get("archived")), -len(item[1])))
            return _clone_json(best_rec), best_fp
        return None

    def exact_folder_registration(self, folder: str | Path, *, active_only: bool = False) -> dict[str, Any] | None:
        """Return a registration explicitly bound to `folder` itself, without climbing to an enclosing Git root."""
        hit = self._best_folder_match(folder, active_only=active_only, exact_only=True)
        return hit[0] if hit is not None else None

    def project_root_for(self, path: str | Path, *, slug: str | None = None) -> str | None:
        """Resolve the project working directory for `path` without climbing out of an explicitly identified or
        registered subdirectory project to an enclosing Git repository's toplevel."""
        eff_slug = str(slug or "").strip() if (slug and valid_slug(str(slug).strip())) else ""
        path_obj = Path(path)
        is_dir = False
        resolved_str = ""
        with contextlib.suppress(OSError):
            is_dir = path_obj.is_dir()
            if is_dir:
                resolved_str = str(path_obj.resolve())
        if eff_slug:
            rec = self.ctx.store.registration(eff_slug)
            if isinstance(rec, dict):
                rec_folders = project_folders(rec)
                if is_dir:
                    best_nested = ""
                    for f in rec_folders:
                        with contextlib.suppress(OSError):
                            fp = str(Path(f["path"]).resolve())
                            if fp == resolved_str:
                                return fp
                            if resolved_str.startswith(fp + "/") or resolved_str.startswith(fp + os.sep):
                                if len(fp) > len(best_nested):
                                    best_nested = fp
                    if best_nested:
                        return best_nested
                    git_root = self.ctx.git.project_root(path)
                    if git_root:
                        with contextlib.suppress(OSError):
                            gr = str(Path(git_root).resolve())
                            for f in rec_folders:
                                if str(Path(f["path"]).resolve()) == gr:
                                    return gr
                    return resolved_str
                if rec_folders:
                    return rec_folders[0]["path"]
                if rec.get("repo"):
                    return str(rec["repo"])
            if is_dir:
                return resolved_str
            return self.ctx.git.project_root(path)

        if is_dir:
            exact = self._best_folder_match(resolved_str, exact_only=True)
            if exact is not None:
                return exact[1]
            git_root = self.ctx.git.project_root(path)
            if git_root:
                with contextlib.suppress(OSError):
                    gr = str(Path(git_root).resolve())
                    nested = self._best_folder_match(resolved_str, active_only=True)
                    if nested is not None:
                        fp = nested[1]
                        if fp != gr and not (gr.startswith(fp + "/") or gr.startswith(fp + os.sep)):
                            return fp
            return git_root
        return self.ctx.git.project_root(path)

    def _folder_match_registration(self, root: str | Path, *, active_only: bool = False) -> dict[str, Any] | None:
        """Find the registration owning `root` (checking `folders[]` and legacy `repo`, exact then deepest nested)."""
        if not root:
            return None
        hit = self._best_folder_match(root, active_only=active_only)
        if hit is not None:
            return hit[0]
        slug_cand = project_slug(root)
        direct = self.ctx.store.registration(slug_cand)
        if direct and direct.get("archived") and active_only:
            direct = None
        return direct

    def registration_for_start(
        self,
        folder: str,
        *,
        slug: str | None,
        name: str,
        exact_folder: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve an explicit slug or folder for start. Archived folders only identify an unnamed exact restart."""
        if slug:
            return self.ctx.store.registration(slug)
        if exact_folder:
            return self.exact_folder_registration(folder, active_only=bool(name))
        owner = self.pm_record(folder)
        if not owner or not owner.get("archived"):
            return owner
        # Check the requested folder itself: pm_record may have resolved it to an archived Git root.
        candidate = self._folder_match_registration(folder, active_only=bool(name or slug))
        if candidate:
            if not candidate.get("archived"):
                return candidate
            resolved = Path(folder).resolve()
            folders = project_folders(candidate)
            if any(Path(entry["path"]).resolve() == resolved for entry in folders):
                return candidate
            if not folders and self.ctx.home.project(registration_slug(candidate)).root.resolve() == resolved:
                return candidate
        return None

    def owns_pm_label(self, rec: Mapping[str, Any], labels: Any) -> bool:
        """Match hc's PM label to this registration, including unambiguous legacy folder-name labels."""
        label = labels.get("pm") if isinstance(labels, Mapping) else None
        if not isinstance(label, str) or not label:
            return False
        slug = registration_slug(rec)
        if label == slug:
            return True
        if label != Path(str(rec.get("repo") or "")).name:
            return False
        # Older seat processes label themselves with the repository basename, even for a custom slug.
        return not any(
            registration_slug(other) != slug and not other.get("archived")
            and label in (registration_slug(other), Path(str(other.get("repo") or "")).name)
            for other in self.ctx.store.registrations()
        )

    def _hc_pm_impl(self, root: str | Path | None) -> dict[str, Any] | None:
        if not root:
            return None
        try:
            rec = self.pm_record(root) or {}
        except StoreError:
            rec = {}
        if rec.get("runtime") != "hc" or not rec.get("terminal"):
            return None
        info = self.ctx.hc.get(rec["terminal"])
        if info is None:
            return None
        if isinstance(info.raw, Mapping) and info.raw:
            self.last_hc_raw[str(rec["terminal"])] = dict(info.raw)
        if info.state != "live" or not self.owns_pm_label(rec, info.labels):
            return None
        term = dict(info.raw) if isinstance(info.raw, Mapping) and info.raw else {
            "address": info.address,
            "state": info.state,
            "labels": dict(info.labels),
            "cwd": info.cwd,
            "status": {"state": info.agent_state} if info.agent_state else {},
        }
        if not self.seat_says_alive(root, rec, term):
            return None
        cwd = info.raw.get("cwd") if isinstance(info.raw, Mapping) and info.raw else (info.cwd or None)
        return {
            "pane_id": f"hc:{rec['terminal']}",
            "name": rec["name"],
            "cwd": cwd,
            "agent_status": info.agent_state,
            "workspace_id": "",
        }

    def hc_pm(self, root: str | Path | None) -> dict[str, Any] | None:
        """The registered herdr-core PM of the project at root, if its terminal is live and still labelled pm=<project>."""
        if self._hc_pm_fn is not None:
            return self._hc_pm_fn(root)
        if getattr(self.ctx, "_legacy", False) and hc_pm is not _DEFAULT_HC_PM:
            return hc_pm(root)
        return self._hc_pm_impl(root)

    def _find_pm_impl(self, listing: list[dict[str, Any]] | None = None, repo: str | Path | None = None) -> dict[str, Any] | None:
        listing = self.ctx.tui.agents() if listing is None else listing
        if isinstance(repo, str) and SLUG_RE.match(repo) and (
            self.ctx.store.registration(repo) is not None or not Path(repo).is_dir()
        ):
            in_hc = self.hc_pm(repo)
            if in_hc:
                return in_hc
            want = f"pm-{repo}"
            pms = [a for a in listing if a.get("name") == want]
            pms.sort(key=lambda a: a.get("workspace_id") != self.ctx.workspace)
            return pms[0] if pms else None
        root = self.project_root_for(repo or ".")
        if not root:
            return None
        in_hc = self.hc_pm(root)
        if in_hc:
            return in_hc
        rec = self.pm_record(root)
        slug = registration_slug(rec) if isinstance(rec, Mapping) else ""
        want = f"pm-{slug}" if slug else pm_name(root)
        pms = [a for a in listing if a.get("name") == want]
        pms.sort(key=lambda a: a.get("workspace_id") != self.ctx.workspace)
        return pms[0] if pms else None

    def find_pm(self, listing: list[dict[str, Any]] | None = None, repo: str | Path | None = None) -> dict[str, Any] | None:
        """The PM agent for the project containing repo (default: the current directory).

        The PM is the herdr agent named pm-<project slug>, or the herdr-core terminal its registration names
        (runtime "hc"); outside a repository there is none. The registration decides when both exist.
        """
        if getattr(self.ctx, "_legacy", False) and find_pm is not _DEFAULT_FIND_PM:
            if listing is None and repo is None:
                return find_pm()
            if listing is None:
                return find_pm(repo=repo)
            if repo is None:
                return find_pm(listing)
            return find_pm(listing, repo)
        return self._find_pm_impl(listing=listing, repo=repo)

    def _pm_record_impl(self, repo: str | Path | None) -> dict[str, Any] | None:
        if isinstance(repo, str) and SLUG_RE.match(repo):
            direct = self.ctx.store.registration(repo)
            if direct is not None:
                return direct
        root = self.project_root_for(repo or ".")
        if not root:
            return None
        return self._folder_match_registration(root)

    def pm_record(self, repo: str | Path | None) -> dict[str, Any] | None:
        """The registration file of the PM for repo, or None."""
        if self._pm_record_fn is not None:
            return self._pm_record_fn(repo)
        if getattr(self.ctx, "_legacy", False) and pm_record is not _DEFAULT_PM_RECORD:
            return pm_record(repo)
        return self._pm_record_impl(repo)

    def active_pm_record(self, repo: str | Path | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """`(active, archived)`: the live registration that owns repo by path, never an archived one, and the archived
        registration that would have matched when no live one does (so a caller can refuse instead of filing work
        into a project nobody watches)."""
        rec = self.pm_record(repo)
        if rec is None or not rec.get("archived"):
            return rec, None
        live = None
        if not (isinstance(repo, str) and SLUG_RE.match(repo) and self.ctx.store.registration(repo) is not None):
            root = self.project_root_for(repo or ".")
            live = self._folder_match_registration(root, active_only=True) if root else None
        return (live, None) if live is not None else (None, rec)

    def recipient_gap(self, rec: Mapping[str, Any] | None) -> str:
        """Why events filed under registration `rec` reach no PM: `unregistered`, `archived` or `no_pm` (no app
        terminal or TUI session to deliver to); "" when a PM can receive them."""
        if not isinstance(rec, Mapping):
            return "unregistered"
        if rec.get("archived"):
            return "archived"
        if rec.get("runtime") == "hc" and rec.get("terminal"):
            return ""
        pane = str(rec.get("pane") or "")
        if rec.get("runtime") != "hc" and not pane.startswith("hc:") and (pane or rec.get("session")):
            return ""  # a herdr TUI PM: its deliverer types into that pane
        return "no_pm"

    def no_recipient_warning(self, target: str, gap: str) -> str:
        """The line that says events for `target` reach no PM, and why (`gap` from `recipient_gap`)."""
        tr = self.ctx.config.tr
        why = {
            "unregistered": tr("no PM is registered for it", "它没有登记 PM"),
            "archived": tr("its project is archived", "它所属的项目已归档"),
        }.get(gap, tr("its PM has no live terminal to deliver to", "它的 PM 没有可投递的在线终端"))
        return tr(
            f"warning: nobody will receive events for {target}: {why}; reports there stay in the ledger only",
            f"警告：{target} 的事件没有接收者：{why}；汇报只会留在台账里，不会送达任何 PM",
        )

    def coordinator(self, repo: str | Path | None) -> Coordinator | None:
        rec = self.pm_record(repo)
        return Coordinator(rec) if isinstance(rec, dict) else None

    def get(self, slug: str) -> Project | None:
        rec = self.ctx.store.registration(slug)
        return Project(slug, rec) if isinstance(rec, dict) else None

    def status_scope(self, tasks: list[dict[str, Any]], repo: str | Path, everything: bool = False) -> str | None:
        """The project `status` lists by default: the one at repo, when a PM is registered for that very folder or the
        ledger has tasks in it; its tasks include those in folders under it (in_scope). None lists every project: --all,
        a folder that is no project, or the hub's folder (it sits in the ledger home and coordinates every project)."""
        root = None if everything else self.ctx.git.project_root(repo)
        if not root or Path(root).resolve().is_relative_to(self.ctx.home.root.resolve()):
            return None
        path = self.ctx.home.registration(project_slug(root))
        try:
            registered = path.exists() and json.loads(path.read_text()).get("repo") == root
        except (OSError, ValueError):
            registered = False
        return root if registered or any(t.get("repo") == root for t in tasks) else None

    def _app_pm_impl(self, repo: str | Path | None) -> dict[str, Any] | None:
        if not repo:
            return None
        rec = self.pm_record(repo)
        return rec if rec and rec.get("runtime") == "hc" and rec.get("terminal") and not rec.get("archived") else None

    def app_pm(self, repo: str | Path | None) -> dict[str, Any] | None:
        """The registration of repo's PM when it runs in the desktop app (a herdr-core terminal), else None: only such
        a PM has events delivered to it."""
        if getattr(self.ctx, "_legacy", False) and app_pm is not _DEFAULT_APP_PM:
            return app_pm(repo)
        return self._app_pm_impl(repo)

    def pm_panes(self, repo: str | Path | None) -> set[str]:
        """The terminals the PM of repo's project writes from: its own and the one it took over from."""
        rec = self.pm_record(repo) or {}
        return {rec.get("pane"), (rec.get("previous") or {}).get("pane")} - {None, ""}

    def find_display_name_conflict(self, display_name: str, *, exclude_slug: str = "") -> dict[str, Any] | None:
        """Return another project's registration that already uses `display_name` (case-insensitive), else None."""
        want = str(display_name or "").strip().casefold()
        if not want:
            return None
        regs = self.ctx.home.registrations
        for path in sorted(regs.glob("*.json")) if regs.exists() else []:
            if exclude_slug and path.stem == exclude_slug:
                continue
            try:
                rec = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(rec, dict):
                continue
            if exclude_slug and registration_slug(rec, path.stem) == exclude_slug:
                continue
            if project_display_name(rec).casefold() == want:
                return rec
        return None

    def registered_repo(self, project: str | Path) -> str | None:
        """The folder of a project given as its folder, or as the name it is registered under."""
        if Path(project).is_dir():
            return self.project_root_for(project)
        regs = self.ctx.home.registrations
        for path in sorted(regs.glob("*.json")) if regs.exists() else []:
            with contextlib.suppress(OSError, ValueError):
                rec = json.loads(path.read_text())
                if not isinstance(rec, dict):
                    continue
                folders = project_folders(rec)
                repo_val = str(rec.get("repo") or (folders[0]["path"] if folders else "") or "")
                if not repo_val:
                    continue
                candidates = (
                    rec.get("display_name"),
                    rec.get("space_name"),
                    rec.get("project"),
                    rec.get("name"),
                    rec.get("slug"),
                    path.stem,
                )
                if project in candidates:
                    return repo_val
        return None

    def pm_records(self) -> list[dict[str, Any]]:
        out = []
        regs = self.ctx.home.registrations
        for path in sorted(regs.glob("*.json")) if regs.exists() else []:
            with contextlib.suppress(OSError, ValueError):
                rec = json.loads(path.read_text())
                out.append({**rec, "name": rec.get("name") or "", "project": rec.get("project") or "",
                            "repo": rec.get("repo") or ""})
        return out


    def pm_record_for_project(self, project: str) -> dict[str, Any] | None:
        regs = self.ctx.home.registrations
        for p in regs.glob("*.json") if regs.exists() else []:
            try:
                rec = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if project in (rec.get("project"), rec.get("display_name"), rec.get("space_name")):
                return rec
        return None

    def resolve_project_slug(self, target: Any) -> str:
        """Resolve a project slug, PM name (pm-<slug>), registered project/display name or folder to its canonical slug."""
        if not isinstance(target, str) or not target:
            return ""
        if SLUG_RE.match(target):
            if self.ctx.store.has_project(target):
                return target
            if target.startswith("pm-") and SLUG_RE.match(target[3:]) and self.ctx.store.has_project(target[3:]):
                return target[3:]
        with contextlib.suppress(OSError):
            if Path(target).is_dir():
                root = self.project_root_for(target)
                if root:
                    hit = self._folder_match_registration(root)
                    if hit:
                        rslug = registration_slug(hit)
                        if rslug:
                            return rslug
                    return project_slug(root)
        target_cf = target.casefold()
        for rec in self.ctx.store.registrations():
            names = [str(rec.get(k) or "") for k in ("slug", "display_name", "space_name", "project", "name")]
            if target in names or any(n and n.casefold() == target_cf for n in names):
                rslug = registration_slug(rec)
                if rslug:
                    return rslug
        return target


def seat_says_alive(repo: Any, rec: Any, term: Any = None) -> bool:
    """What the registered seat check says of a seated PM's registration (the deliverer asks it on each look)."""
    return ProjectRegistry(Context.from_env()).seat_says_alive(repo, rec, term)


def hc_pm(root: str | Path | None) -> dict[str, Any] | None:
    """The registered herdr-core PM of the project at root, if its terminal is live and still labelled pm=<project>."""
    return ProjectRegistry(Context.from_env())._hc_pm_impl(root)


_DEFAULT_HC_PM = hc_pm


def find_pm(listing: list[dict[str, Any]] | None = None, repo: str | Path | None = None) -> dict[str, Any] | None:
    """The PM agent for the project containing repo (default: the current directory)."""
    return ProjectRegistry(Context.from_env())._find_pm_impl(listing=listing, repo=repo)


_DEFAULT_FIND_PM = find_pm


def pm_record(repo: str | Path | None) -> dict[str, Any] | None:
    """The registration file of the PM for repo, or None."""
    return ProjectRegistry(Context.from_env())._pm_record_impl(repo)


_DEFAULT_PM_RECORD = pm_record


def status_scope(tasks: list[dict[str, Any]], repo: str | Path, everything: bool = False) -> str | None:
    """The project `status` lists by default."""
    return ProjectRegistry(Context.from_env()).status_scope(tasks, repo, everything=everything)


def app_pm(repo: str | Path | None) -> dict[str, Any] | None:
    """The registration of repo's PM when it runs in the desktop app (a herdr-core terminal), else None."""
    return ProjectRegistry(Context.from_env())._app_pm_impl(repo)


_DEFAULT_APP_PM = app_pm


def pm_panes(repo: str | Path | None) -> set[str]:
    """The terminals the PM of repo's project writes from: its own and the one it took over from."""
    return ProjectRegistry(Context.from_env()).pm_panes(repo)


def registered_repo(project: str | Path) -> str | None:
    """The folder of a project given as its folder, or as the name it is registered under."""
    return ProjectRegistry(Context.from_env()).registered_repo(project)


def pm_records() -> list[dict[str, Any]]:
    return ProjectRegistry(Context.from_env()).pm_records()


def pm_record_for_project(project: str) -> dict[str, Any] | None:
    return ProjectRegistry(Context.from_env()).pm_record_for_project(project)


def resolve_project_slug(target: Any) -> str:
    """Resolve a project slug, PM name (pm-<slug>), registered project name or folder to its canonical slug."""
    return ProjectRegistry(Context.from_env()).resolve_project_slug(target)
