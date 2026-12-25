# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""``git-remote-particles``: a read-only git remote helper over the engine API.

git runs ``git-remote-particles <remote> <address>`` for a URL of the form
``particles::<address>`` and talks to it over stdin and stdout. This helper
speaks the ``import`` capability: ``list`` names one branch, ``main``, and
``import`` writes a ``git fast-import`` stream of the commits the store's
history log adds since the last fetch.

What it reads, all over the engine's HTTP API: the history log
(``GET /history``) from the last ``seq`` this clone replayed, and the records
those rows name (``GET /history/records``), read in pages over the fetch's
range, each of which the engine records as one served result.
The replay itself is
``replay.py``, a pure function of those values.

What it keeps, under ``$GIT_DIR/particles/<remote>/``: the fast-import marks,
which name every commit and every belief text already streamed; the replay
state, which records the helper's format version (the slug map is also
written alone, as ``slugs.json``); and, apart from it, each belief's record in
``beliefs.sqlite``, read one belief at a time so a pull loads only the
beliefs it touches. A belief's text is streamed once as a blob and named by
its mark afterwards, so a pull fetches and sends only new texts. A fetch's new
state and belief rows are staged, and promoted only once the marks file shows
fast-import stored its head, so a failed import never leaves the state ahead
of the repository.

What it refuses:

- a push: the helper is read-only;
- a URL that carries credentials, since git writes remote URLs to
  ``.git/config`` and its logs; the bearer comes from
  ``PARTICLES_ENGINE_TOKEN`` or the checked token file, and goes
  only to the engine this installation is configured for: any other address is
  read without it, since the URL may be somebody else's (RC1);
- plain ``http`` to anything but a loopback host, which would send the bearer
  in the clear;
- an ``observer_project`` in the URL and a project-bound key: the first slice
  serves the unscoped view only;
- a fetch after a hard delete reached history this clone already holds, and
  a fetch into a clone whose state names another format version, or none (a
  first-slice clone): the clone must be deleted and cloned again (
  §4). Either leaves the branch unchanged.
"""

from __future__ import annotations

import ipaddress
import json
import os
import sqlite3
import sys
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import IO, Any
from urllib.parse import parse_qsl, urlsplit

import httpx

from particles.egress import UncoveredEventLoop, run_armed
from particles.git_remote.replay import (
    COMMITTER,
    FORMAT_VERSION,
    Belief,
    Change,
    Commit,
    EventInfo,
    MalformedBeliefId,
    ReplayState,
    checked_id,
    close_groups,
    erasure_from,
    find_rewrite,
    group_changes,
    replay,
)
from particles.secrets import EngineTokenFileError

__all__ = ["HelperError", "RemoteTarget", "main", "parse_remote_url"]

#: The one branch a clone holds.
BRANCH = "refs/heads/main"

#: How many log rows one feed page asks for; the engine clamps it.
_PAGE = 1000

_SCOPE_DEFERRED = (
    "The first slice serves the unscoped view only; a per-project history is deferred."
)

_READ_ONLY = (
    "particles:: remotes are read-only. Change the store through its own "
    "write paths; `git pull` then brings the change into this clone."
)


class HelperError(Exception):
    """A refusal or failure, reported to the user on stderr."""


@dataclass(frozen=True)
class RemoteTarget:
    """The engine a ``particles::`` URL names."""

    base_url: str
    store: str | None = None


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_remote_url(address: str) -> RemoteTarget:
    """Check the address after ``particles::`` and return the engine it names.

    Refuses credentials, an ``observer_project``, any query parameter but
    ``store``, a scheme other than ``http`` / ``https``, and plain ``http`` to
    a host that is not loopback. Makes no request.
    """
    parts = urlsplit(address)
    if parts.username is not None or parts.password is not None:
        raise HelperError(
            "refusing a particles:: URL that carries credentials: git writes remote URLs to "
            ".git/config and its logs. Set PARTICLES_ENGINE_TOKEN or "
            "PARTICLES_ENGINE_TOKEN_FILE instead."
        )
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise HelperError(f"a particles:: URL names an http or https engine, not {address!r}")
    if parts.scheme == "http" and not _is_loopback(parts.hostname):
        raise HelperError(
            "refusing plain http to a host that is not loopback: the bearer would cross the "
            "network in the clear. Use https."
        )
    store: str | None = None
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key == "observer_project":
            raise HelperError(f"refusing an observer_project URL. {_SCOPE_DEFERRED}")
        if key != "store" or not value:
            raise HelperError(f"unknown parameter {key!r} in the particles:: URL")
        store = value
    base = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"
    return RemoteTarget(base_url=base, store=store)


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------


@dataclass
class _Files:
    root: Path

    @property
    def marks(self) -> Path:
        return self.root / "marks"

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def pending(self) -> Path:
        return self.root / "state.pending.json"

    @property
    def slugs(self) -> Path:
        return self.root / "slugs.json"

    @property
    def beliefs(self) -> Path:
        return self.root / "beliefs.sqlite"


def _marked(marks: Path, mark: int) -> bool:
    if not marks.exists():
        return False
    prefix = f":{mark} "
    with marks.open(encoding="ascii") as handle:
        return any(line.startswith(prefix) for line in handle)


def _owner_only(path: Path) -> None:
    """Create ``path`` empty if absent, readable by its owner only.

    These files hold claim texts and source names fetched from the store.
    """
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
    os.chmod(path, 0o600)


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    _owner_only(tmp)
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


class BeliefTable(MutableMapping[str, Belief]):
    """The replay's beliefs, kept in SQLite and read one at a time.

    A clone's beliefs are most of its replay state (80,220 on the measured
    store), and a pull touches a few of them, so they are not read and written
    whole on every fetch. A belief read or written during a fetch stays in
    memory; :meth:`stage` writes those to the ``pending`` table, and
    :meth:`promote` moves them into ``beliefs`` once fast-import stored the
    fetch's head, as ``state.pending.json`` is promoted.
    """

    def __init__(self, path: Path) -> None:
        _owner_only(path)
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS beliefs (id TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS pending (id TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self.cache: dict[str, Belief] = {}

    def __getitem__(self, key: str) -> Belief:
        known = self.cache.get(key)
        if known is not None:
            return known
        row = self.db.execute("SELECT v FROM beliefs WHERE id = ?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        belief = Belief.decode(json.loads(row[0]))
        self.cache[key] = belief
        return belief

    def __setitem__(self, key: str, value: Belief) -> None:
        self.cache[key] = value

    def __delitem__(self, key: str) -> None:
        raise TypeError("the replay never forgets a belief")

    def __iter__(self) -> Iterator[str]:
        stored = (row[0] for row in self.db.execute("SELECT id FROM beliefs"))
        yield from dict.fromkeys([*self.cache, *stored])

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def stage(self, *, fresh: bool = False) -> None:
        """Write every belief this fetch read or changed to ``pending``, replacing it.

        A replay from ``seq`` 1 (``fresh``) writes straight into ``beliefs``:
        until its state is promoted there is no state, and the next fetch
        empties the table and starts over.
        """
        compact = (",", ":")
        rows = [(pid, json.dumps(b.encode(), separators=compact)) for pid, b in self.cache.items()]
        self.db.execute("BEGIN")
        self.db.execute("DELETE FROM pending")
        if fresh:
            self.db.executemany("INSERT OR REPLACE INTO beliefs VALUES (?, ?)", rows)
        else:
            self.db.executemany("INSERT INTO pending VALUES (?, ?)", rows)
        self.db.execute("COMMIT")

    def promote(self) -> None:
        """Move ``pending`` into ``beliefs``: fast-import stored the head they lead to."""
        self.db.execute("BEGIN")
        self.db.execute("INSERT OR REPLACE INTO beliefs SELECT id, v FROM pending")
        self.db.execute("DELETE FROM pending")
        self.db.execute("COMMIT")

    def discard(self) -> None:
        """Drop ``pending``: the import that would have stored its head failed."""
        self.db.execute("DELETE FROM pending")

    def reset(self) -> None:
        """Forget every belief, for a replay from ``seq`` 1."""
        self.db.execute("BEGIN")
        self.db.execute("DELETE FROM beliefs")
        self.db.execute("DELETE FROM pending")
        self.db.execute("COMMIT")
        self.cache.clear()


def load_state(files: _Files, beliefs: BeliefTable) -> ReplayState | None:
    """The replay state this clone stands at, promoting a pending one fast-import stored.

    ``None`` means the replay starts from ``seq`` 1, and ``beliefs`` has been
    emptied for it. A state made under another format version, or none, stops
    the fetch.
    """
    if files.pending.exists():
        raw = json.loads(files.pending.read_text(encoding="utf-8"))
        head = raw.get("head_mark")
        if head is None or _marked(files.marks, int(head)):
            beliefs.promote()
            files.pending.replace(files.state)
        else:
            beliefs.discard()
            files.pending.unlink()
    else:
        beliefs.discard()
    if not files.state.exists():
        beliefs.reset()
        return None
    raw = json.loads(files.state.read_text(encoding="utf-8"))
    found = raw.get("format") if isinstance(raw, dict) else None
    if found != FORMAT_VERSION:
        made = "before format versions were recorded" if found is None else f"by format {found}"
        raise HelperError(
            f"history was rewritten: this clone was made {made}, and this helper writes "
            f"format {FORMAT_VERSION}, so its commits differ from every commit here. "
            "Delete the clone and clone again."
        )
    state = ReplayState.from_json(raw, beliefs=beliefs)
    if state.head_mark is not None and not _marked(files.marks, state.head_mark):
        # The repository lost what the state describes; start over.
        beliefs.reset()
        return None
    return state


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])
    return response.text[:300]


class _Engine:
    def __init__(self, client: httpx.AsyncClient, target: RemoteTarget) -> None:
        self.client = client
        self.target = target
        self.now: datetime | None = None

    def _params(self, extra: Mapping[str, Any]) -> dict[str, Any]:
        params = dict(extra)
        if self.target.store:
            params["store"] = self.target.store
        return params

    def _check(self, response: httpx.Response) -> None:
        from particles.http import is_configured_engine

        if response.status_code == 401 and not is_configured_engine(self.target.base_url):
            raise HelperError(
                f"the engine at {self.target.base_url} asks for a key, and none was sent. "
                "The engine token goes only to the engine in engine.base_url "
                "(PARTICLES_ENGINE_BASE_URL), or to one on this machine when that is unset. "
                "If this engine is yours, set it to this address."
            )
        if response.status_code >= 400:
            raise HelperError(f"the engine answered {response.status_code}: {_detail(response)}")
        date = response.headers.get("date")
        if date:
            self.now = parsedate_to_datetime(date).astimezone(UTC)

    async def history(self, after: int, limit: int = _PAGE) -> list[Change]:
        changes: list[Change] = []
        cursor: int | None = after
        while cursor is not None:
            response = await self.client.get(
                "/history", params=self._params({"after": cursor, "limit": limit})
            )
            self._check(response)
            body = response.json()
            try:
                changes.extend(Change.from_json(raw) for raw in body["changes"])
            except ValueError as exc:
                raise HelperError(str(exc)) from None
            cursor = body["next"]
            if limit == 1:
                break
        return changes

    async def row(self, seq: int) -> Change | None:
        rows = await self.history(seq - 1, limit=1)
        return rows[0] if rows and rows[0].seq == seq else None

    async def records(self, after: int, through: int) -> dict[str, Any]:
        """Every page of the records the rows ``after < seq <= through`` name, merged."""
        merged: dict[str, Any] = {"particles": {}, "entries": {}, "events": {}}
        cursor: int | None = after
        while cursor is not None:
            response = await self.client.get(
                "/history/records",
                params=self._params({"after": cursor, "through": through, "limit": _PAGE}),
            )
            self._check(response)
            page = response.json()
            for key in merged:
                merged[key].update(page.get(key) or {})
            cursor = page.get("next")
        return merged


# ---------------------------------------------------------------------------
# A fetch
# ---------------------------------------------------------------------------


@dataclass
class Fetch:
    """What one fetch computed: the commits to write and the state after them."""

    commits: list[Commit] = field(default_factory=list)
    state: ReplayState = field(default_factory=ReplayState)
    #: Whether the replay started from ``seq`` 1.
    fresh: bool = False


async def _redacted(engine: _Engine, state: ReplayState, changes: Sequence[Change]) -> list[str]:
    found: list[str] = []
    for change in changes:
        subject = change.subject_id
        if change.kind != "subject_deleted" or subject is None:
            continue
        if state.names.get(subject) is None or subject not in state.subject_created_seq:
            continue
        created = await engine.row(state.subject_created_seq[subject])
        if created is not None and created.get("name") is None:
            found.append(subject)
    return found


async def compute_fetch(
    engine: _Engine,
    state: ReplayState | None,
    beliefs: MutableMapping[str, Belief] | None = None,
) -> Fetch:
    """Read the log since ``state`` and replay it into commits.

    ``beliefs`` is the table a replay from ``seq`` 1 (``state`` is ``None``) keeps its beliefs in.
    """
    fresh = state is None
    if state is None:
        state = ReplayState(beliefs=beliefs if beliefs is not None else {})
    current = state
    changes = await engine.history(current.cursor)
    if not fresh:
        rewrite = find_rewrite(current, changes, await _redacted(engine, current, changes))
        if rewrite is not None:
            day = rewrite.recorded_at.date().isoformat()
            raise HelperError(
                f"history was rewritten by a hard delete on {day} (log row {rewrite.seq}). "
                "This clone still holds content the store has erased, and it can't "
                "fast-forward. Delete the clone and clone again."
            )
    current.erasure = current.erasure.union(erasure_from(changes))

    def source_of(pid: str) -> str | None:
        belief = current.beliefs.get(pid)
        return belief.source if belief else None

    groups = close_groups(group_changes(changes, source_of), engine.now)
    if not groups:
        return Fetch(commits=[], state=current, fresh=fresh)
    # The records the fetched rows name, read page by page; the engine records
    # one content read per page.
    records = await engine.records(current.cursor, groups[-1].last.seq)
    try:
        texts = {
            checked_id(k, "particle"): str(v) for k, v in (records.get("particles") or {}).items()
        }
        entries = {checked_id(k, "entry"): v for k, v in (records.get("entries") or {}).items()}
        for eid in records.get("events") or {}:
            checked_id(eid, "event")
    except ValueError as exc:
        raise HelperError(str(exc)) from None
    infos = {
        eid: EventInfo(raw["event_type"], raw.get("lineage") or {})
        for eid, raw in (records.get("events") or {}).items()
    }
    current.uris.update(entries)
    try:
        commits = replay(current, groups, texts=texts.get, uris=current.uris, events=infos)
    except MalformedBeliefId as exc:
        raise HelperError(
            f"the engine sent belief id {exc.identifier!r}, which is not a canonical UUID; "
            "a belief's file is named by its id, so this fetch stops rather than write it"
        ) from None
    except LookupError as exc:
        raise HelperError(
            f"the store changed during this fetch (belief {exc.args[0]} is gone); fetch again"
        ) from None
    return Fetch(commits=commits, state=current, fresh=fresh)


# ---------------------------------------------------------------------------
# fast-import
# ---------------------------------------------------------------------------


def _data(out: IO[bytes], text: str) -> None:
    raw = text.encode("utf-8")
    out.write(b"data %d\n" % len(raw))
    out.write(raw)
    out.write(b"\n")


def write_stream(
    out: IO[bytes], ref: str, commits: Sequence[Commit], marks: Path, head: int | None
) -> None:
    """Write the fast-import stream for ``commits`` onto ``ref``."""
    out.write(f"feature import-marks-if-exists={marks}\n".encode())
    out.write(f"feature export-marks={marks}\n".encode())
    out.write(b"feature done\n")
    for commit in commits:
        for mark, blob in commit.blobs.items():
            out.write(f"blob\nmark :{mark}\n".encode())
            _data(out, blob)
        out.write(f"commit {ref}\n".encode())
        out.write(f"mark :{commit.mark}\n".encode())
        out.write(f"author {commit.author} <{commit.email}> {commit.timestamp} +0000\n".encode())
        out.write(f"committer {COMMITTER} {commit.timestamp} +0000\n".encode())
        _data(out, commit.message)
        if commit.parent is not None:
            out.write(f"from :{commit.parent}\n".encode())
        for path, content in commit.files.items():
            if content is None:
                out.write(f"D {path}\n".encode())
            elif isinstance(content, int):
                out.write(f"M 100644 :{content} {path}\n".encode())
            else:
                out.write(f"M 100644 inline {path}\n".encode())
                _data(out, content)
        out.write(b"\n")
    if not commits and head is not None:
        out.write(f"reset {ref}\nfrom :{head}\n\n".encode())
    out.write(b"done\n")
    out.flush()


# ---------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------


def _client(target: RemoteTarget) -> httpx.AsyncClient:
    from particles.http import egress_client, engine_token_for

    try:
        token = engine_token_for(target.base_url)
    except EngineTokenFileError as exc:
        raise HelperError(str(exc)) from None
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return egress_client(
        purpose="git remote", base_url=target.base_url, headers=headers, timeout=120.0
    )


class _Session:
    def __init__(self, remote: str, target: RemoteTarget, git_dir: Path) -> None:
        self.remote = remote
        self.target = target
        self.files = _Files(git_dir / "particles" / remote)
        self.ref = f"refs/particles/{remote}/heads/main"
        self.fetch: Fetch | None = None
        self.beliefs: BeliefTable | None = None

    async def _compute(self) -> Fetch:
        self.files.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.files.root, 0o700)
        self.beliefs = BeliefTable(self.files.beliefs)
        state = load_state(self.files, self.beliefs)
        async with _client(self.target) as client:
            return await compute_fetch(_Engine(client, self.target), state, self.beliefs)

    def _run(self) -> Fetch:
        # Through the egress backstop, as every entry point that starts a loop.
        try:
            return run_armed(self._compute())
        except UncoveredEventLoop as exc:
            raise HelperError(str(exc)) from None

    def list_refs(self) -> list[str]:
        self.fetch = self._run()
        if self.fetch.state.head_mark is None:
            return []
        return [f"? {BRANCH}", f"@{BRANCH} HEAD"]

    def import_refs(self, out: IO[bytes]) -> None:
        fetch = self.fetch if self.fetch is not None else self._run()
        # Staged, and promoted by the next fetch once the marks file shows the
        # head; with no new commit the head is already there.
        if self.beliefs is not None:
            self.beliefs.stage(fresh=fetch.fresh)
        _write_json(self.files.pending, fetch.state.to_json(beliefs=False))
        if fetch.commits:
            _write_json(self.files.slugs, fetch.state.slugs)
        write_stream(out, self.ref, fetch.commits, self.files.marks, fetch.state.head_mark)


def serve(
    remote: str,
    address: str,
    stdin: IO[bytes],
    stdout: IO[bytes],
    git_dir: Path,
    log: Callable[[str], None],
) -> int:
    """Run the remote-helper protocol until git closes stdin. Returns the exit code."""
    try:
        target = parse_remote_url(address)
    except HelperError as exc:
        log(f"fatal: {exc}")
        return 1
    session = _Session(remote, target, git_dir)
    try:
        while True:
            line = stdin.readline().decode("utf-8").rstrip("\n")
            if not line:
                return 0
            if line == "capabilities":
                stdout.write(
                    b"import\npush\nrefspec refs/heads/*:refs/particles/%s/heads/*\n\n"
                    % remote.encode()
                )
            elif line == "list":
                for ref in session.list_refs():
                    stdout.write(ref.encode() + b"\n")
                stdout.write(b"\n")
            elif line == "list for-push" or line.startswith("push "):
                log(f"fatal: {_READ_ONLY}")
                return 1
            elif line.startswith("import "):
                # git sends a batch of import lines ended by a blank line.
                while True:
                    more = stdin.readline().decode("utf-8").rstrip("\n")
                    if not more:
                        break
                session.import_refs(stdout)
            else:
                log(f"fatal: unsupported remote-helper command {line!r}")
                return 1
            stdout.flush()
    except HelperError as exc:
        log(f"fatal: {exc}")
        return 1
    except httpx.HTTPError as exc:
        log(f"fatal: could not reach the engine at {target.base_url}: {exc}")
        return 1


def main(argv: Sequence[str] | None = None) -> None:
    """Console entry point: ``git-remote-particles <remote> <address>``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write("usage: git-remote-particles <remote> <address>\n")
        raise SystemExit(2)
    git_dir = os.environ.get("GIT_DIR")
    if not git_dir:
        sys.stderr.write("git-remote-particles is run by git, which sets GIT_DIR\n")
        raise SystemExit(2)

    def log(message: str) -> None:
        sys.stderr.write(message + "\n")
        sys.stderr.flush()

    raise SystemExit(
        serve(args[0], args[1], sys.stdin.buffer, sys.stdout.buffer, Path(git_dir), log)
    )
