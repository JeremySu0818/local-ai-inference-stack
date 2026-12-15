"""Source checkouts, version locks, cache layout and the build lifecycle, shared by every engine.

The stack builds llama.cpp, Basalt and Edge0 from their upstream Git repositories instead of
installing release artifacts.  One place owns that mechanism:

* **Versions** live in ``versions.env`` next to this module, one ``*_REVISION`` key per engine.
  A revision is a release tag or a full commit hash — never a floating branch.
* **Resolution and locking** happen at setup time only.  A tag is resolved to the commit it
  points at and the commit is locked into the build directory's state; if the tag later moves
  upstream, the locked build stays put and setup says so, so a deploy never changes silently.
* **Layout**: every engine builds into its own versioned directory under the XDG cache,
  ``$XDG_CACHE_HOME/local-ai-inference-stack/sources/<engine>/<revision>/``, a detached-HEAD
  checkout that keeps its ``.git`` metadata.  Directories of other revisions are never touched,
  which is what makes switching versions back and forth cheap and rollback possible.
* **Identity**: the state records the resolved commit, a hash of every input that shapes the
  artifacts (dependency revisions, build settings, local patches) and the hashes of the
  artifacts themselves.  Setup re-runs a build only when one of those changed or an artifact
  no longer verifies; everything else is a no-op.
* **Runtime** uses :func:`runtime_dir` and nothing else here: no network, no resolution, no
  git.  It picks the stamped managed build when there is one, and otherwise falls back to the
  pre-source-build install directory of the same engine, so an installation that has not run
  the new ``./setup.sh`` yet keeps serving, and an old build stays reachable for rollback.
  The managed path is a pure function of the revision string, so setup and runtime agree on
  every path without resolving anything.

Nothing at import time touches the network, the home directory or the filesystem: the registry
imports the backend packages into the router, and a process without ``HOME`` must still start.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Callable

FULL_HASH = re.compile(r"^[0-9a-f]{40}$")
TAG_CHARS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
CACHE_APP = "local-ai-inference-stack"

REPOSITORIES = {
    "llama_cpp": "https://github.com/ggml-org/llama.cpp",
    "basalt": "https://github.com/jesdga95/basalt",
    "edge0": "https://github.com/Edge0-AI/Edge0",
    # Edge0's edge0-strata builds its ggml against a pinned llama.cpp commit, not a tag.
    "edge0_ggml": "https://github.com/ggml-org/llama.cpp",
}

REVISION_KEYS = {
    "llama_cpp": "LLAMA_CPP_REVISION",
    "basalt": "BASALT_REVISION",
    "edge0": "EDGE0_REVISION",
    "edge0_ggml": "EDGE0_GGML_REVISION",
}

# Install directories from before the source-build layout, kept on disk for rollback.  The
# runtime falls back to one only while the stamped managed build of the pinned revision does
# not exist; the first ./setup.sh run against the new layout makes the table dormant.
LEGACY_DIRS = {
    "llama_cpp": "llama.cpp-v1.1.1",
    "edge0": "edge0-4a7964d",
    "basalt": "basalt-v0.7.1",
}

STATE_FILE = ".stack/build.json"

RETRY_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 2


class SourceError(RuntimeError):
    """A failure setup should report as-is, with what to do about it."""


class ToolError(SourceError):
    """A build tool is missing; setup reports it with the 127 exit code it always used."""


# --------------------------------------------------------------------------- runtime paths


def cache_root() -> Path:
    """The shared cache root, resolved only when a path is needed (never at import time)."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / CACHE_APP


def slug(revision: str) -> str:
    """The revision as a directory name: filesystem-safe, and the same for setup and runtime."""
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", revision)
    if not clean or clean in (".", ".."):
        raise SourceError(f"revision {revision!r} cannot name a build directory")
    return clean


def revision_of(engine: str) -> str:
    """The pinned revision of one engine, validated as a tag or a full commit hash."""
    from .base import backend_versions

    key = REVISION_KEYS.get(engine)
    if key is None:
        raise SourceError(f"{engine} is not an engine with a revision pin")
    value = backend_versions().get(key, "")
    if not value:
        raise SourceError(f"{key} is missing from versions.env")
    if not FULL_HASH.match(value) and not TAG_CHARS.match(value):
        raise SourceError(
            f"{key}={value!r} is neither a full 40-character commit hash nor a tag name; "
            "versions.env takes a release tag or a full commit hash, never a branch"
        )
    return value


def managed_dir(engine: str, revision: str | None = None) -> Path:
    """The versioned build directory of one engine at its pinned revision.

    A pure function of the revision string: setup builds here and runtime resolves here, so
    the two never disagree and runtime needs no resolution of its own.
    """
    revision = revision if revision is not None else revision_of(engine)
    return cache_root() / "sources" / engine / slug(revision)


def runtime_dir(engine: str) -> Path:
    """The directory the backend launches from: the stamped managed build when it exists.

    Otherwise the pre-source-build install directory of the engine, when one is on disk, and
    otherwise the managed path anyway, so a missing build reports the path setup would create.
    No network and no git: this runs inside the router's serve processes.
    """
    managed = managed_dir(engine)
    if (managed / STATE_FILE).is_file():
        return managed
    legacy = LEGACY_DIRS.get(engine)
    if legacy is not None and (cache_root() / legacy).is_dir():
        return cache_root() / legacy
    return managed


# --------------------------------------------------------------------------- git plumbing


def _git_env() -> dict:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def git(directory: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run one git command in a repository, without a terminal prompt."""
    done = subprocess.run(
        ["git", "-C", str(directory), "-c", "advice.detachedHead=false", *args],
        env=_git_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        raise SourceError(f"git {' '.join(args)} failed in {directory}: {detail}")
    return done


def _retry(what: str, run: Callable[[], None]) -> None:
    """Run a network git command until it succeeds, then report the last failure."""
    last: SourceError | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            run()
            return
        except SourceError as error:
            last = error
            if attempt < RETRY_ATTEMPTS:
                print(
                    f"{what}: attempt {attempt}/{RETRY_ATTEMPTS} failed, retrying ({error})",
                    file=sys.stderr,
                )
                time.sleep(RETRY_DELAY_SECONDS)
    raise SourceError(f"{what} failed after {RETRY_ATTEMPTS} attempts: {last}")


def git_head(directory: Path) -> str | None:
    """The commit HEAD is detached at, or None when the directory is not a checkout."""
    done = git(directory, "rev-parse", "--verify", "HEAD", check=False)
    if done.returncode != 0:
        return None
    return done.stdout.strip() or None


def _tree_dirty(directory: Path) -> bool:
    done = git(directory, "status", "--porcelain", "--untracked-files=no", check=False)
    return done.returncode == 0 and bool(done.stdout.strip())


def ensure_repo(directory: Path, engine: str) -> None:
    """A blobless clone of the engine's repository; the caller checks a commit out of it.

    An existing clone is refreshed from upstream so tag resolution sees current refs.
    """
    url = REPOSITORIES[engine]
    if (directory / ".git").is_dir():
        def fetch():
            # --tags --force: a tag that moved upstream must update the local copy instead
            # of being rejected ("would clobber existing tag"); the lock decides whether the
            # moved resolution is ever used.
            done = git(directory, "fetch", "--tags", "--force", "origin", check=False)
            if done.returncode != 0:
                raise SourceError((done.stderr or done.stdout).strip())
        _retry(f"fetching {url}", fetch)
        return

    def clone():
        directory.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", url, str(directory)],
            env=_git_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if done.returncode != 0:
            raise SourceError((done.stderr or done.stdout).strip())

    _retry(f"cloning {url} into {directory}", clone)


def resolve_commit(directory: Path, engine: str, revision: str) -> str:
    """The commit a revision names, in an existing checkout, against the fetched upstream refs.

    A full commit hash must exist in the repository (fetched by SHA when the clone missed it);
    a tag is read from the fetched refs.  The caller decides what a resolution means — this
    function never mutates HEAD.
    """
    if FULL_HASH.match(revision):
        if git(directory, "cat-file", "-e", f"{revision}^{{commit}}", check=False).returncode == 0:
            return revision

        def fetch_sha():
            done = git(directory, "fetch", "origin", revision, check=False)
            if done.returncode != 0:
                raise SourceError((done.stderr or done.stdout).strip())

        _retry(f"fetching commit {revision} from {REPOSITORIES[engine]}", fetch_sha)
        if git(directory, "cat-file", "-e", f"{revision}^{{commit}}", check=False).returncode == 0:
            return revision
        raise SourceError(
            f"commit {revision} is not in {REPOSITORIES[engine]}: "
            f"check {REVISION_KEYS.get(engine, 'the revision')} in versions.env"
        )

    done = git(directory, "rev-parse", "--verify", f"refs/tags/{revision}^{{commit}}", check=False)
    if done.returncode != 0:
        raise SourceError(
            f"tag {revision} is not in {REPOSITORIES[engine]}: check "
            f"{REVISION_KEYS.get(engine, 'the revision')} in versions.env "
            "(a tag or a full commit hash, never a branch)"
        )
    return done.stdout.strip()


def prepare_tree(directory: Path, commit: str) -> None:
    """Detached HEAD at ``commit`` with pristine tracked files, so patches apply cleanly."""
    if git_head(directory) == commit and not _tree_dirty(directory):
        return
    done = git(directory, "checkout", "--detach", "--force", commit, check=False)
    if done.returncode != 0:
        raise SourceError(f"checking out {commit[:12]} failed: {(done.stderr or done.stdout).strip()}")


# --------------------------------------------------------------------------- build lifecycle


def require_tools(tools: dict[str, str]) -> None:
    """Every entry must be on PATH; the message names the tool and how to get it."""
    import shutil

    for tool, hint in tools.items():
        if shutil.which(tool) is None:
            raise ToolError(f"Missing {tool}, required to build. {hint}")


def build_jobs() -> int:
    """The compile parallelism: MAX_JOBS when it is a positive integer, else the CPU count."""
    raw = os.environ.get("MAX_JOBS", "")
    if raw:
        try:
            jobs = int(raw)
        except ValueError:
            raise SourceError(f"MAX_JOBS={raw!r} is not an integer") from None
        if jobs < 1:
            raise SourceError("MAX_JOBS must be at least 1")
        return jobs
    return os.cpu_count() or 1


def run(cmd: list[str], *, cwd: Path | None = None, what: str) -> None:
    """Run one build command with its output on the terminal; a failure names the command."""
    print(f"==> {what}", flush=True)
    done = subprocess.run(cmd, cwd=cwd)
    if done.returncode != 0:
        raise SourceError(f"{what} failed (exit {done.returncode}): {shlex.join(cmd)}")


def state_path(directory: Path) -> Path:
    return directory / STATE_FILE


def read_state(directory: Path) -> dict | None:
    try:
        state = json.loads(state_path(directory).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def write_state(directory: Path, state: dict) -> None:
    path = state_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@contextlib.contextmanager
def build_lock(engine: str, revision: str):
    """One build at a time per engine revision.

    The lock file lives beside the checkouts, not inside one: ``git clone`` refuses a
    destination directory that is not empty, and the lock has to exist before the clone
    does.  The OS drops the lock when a builder dies, which is what lets an interrupted
    setup be resumed by the next one.
    """
    lock_path = cache_root() / "locks" / f"{slug(engine)}.{slug(revision)}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def digest(inputs: dict) -> str:
    """A stable hash of the inputs that shape the artifacts of one build."""
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            hasher.update(block)
    return hasher.hexdigest()


def record_artifacts(directory: Path, artifacts: tuple[str, ...]) -> dict:
    """Hash and size every artifact of a finished build; a missing one is a build failure."""
    recorded = {}
    for relative in artifacts:
        path = directory / relative
        if not path.is_file():
            raise SourceError(f"the build finished without its artifact {relative}")
        recorded[relative] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    return recorded


def verify_artifacts(directory: Path, recorded: dict) -> bool:
    """True when every recorded artifact is still there, the same size and the same bytes."""
    for relative, entry in recorded.items():
        path = directory / relative
        try:
            if path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
                return False
        except (OSError, TypeError, KeyError, ValueError):
            return False
    return True


def run_cli(action: Callable[[], None]) -> None:
    """The exit-code contract every ``build`` command shares: 127 for a missing tool, 1 else."""
    try:
        action()
    except ToolError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(127) from None
    except SourceError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from None


def provision(
    engine: str,
    *,
    tools: dict[str, str],
    config: Callable[[Path], dict],
    steps: Callable[[Path, str], None],
    artifacts: tuple[str, ...],
    revision: str | None = None,
) -> None:
    """Resolve, check out, build, verify and stamp one engine, or do nothing when current.

    ``config(directory)`` returns the inputs that shape the artifacts (dependency revisions,
    build settings, local patches); when the checkout is not there yet it reports those
    entries as absent, and the stamped state always uses the values read after the build.
    ``steps(directory, commit)`` runs the engine's own build commands against a pristine
    detached checkout.  The whole lifecycle holds one lock per directory, so parallel setups
    of the same engine serialize and setups of different engines run side by side.  An
    interrupted build leaves no state behind; the next run resets the tree, reapplies the
    patches and builds again.
    """
    require_tools(tools)
    revision = revision if revision is not None else revision_of(engine)
    directory = managed_dir(engine, revision)

    with build_lock(engine, revision):
        state = read_state(directory)
        if (
            state is not None
            and state.get("revision") == revision
            and (directory / ".git").is_dir()
            and git_head(directory) == state.get("commit")
            and state.get("config") == digest(config(directory))
            and state.get("artifacts")
            and verify_artifacts(directory, state["artifacts"])
        ):
            return

        ensure_repo(directory, engine)
        resolved = resolve_commit(directory, engine, revision)
        commit = resolved
        if state is not None and state.get("revision") == revision and state.get("commit"):
            if state["commit"] != resolved:
                key = REVISION_KEYS.get(engine, "the revision")
                print(
                    f"{engine}: {revision} now points at {resolved[:12]}, but the locked build "
                    f"stays at {state['commit'][:12]}; change {key} in versions.env to move it",
                    file=sys.stderr,
                )
                commit = state["commit"]

        prepare_tree(directory, commit)
        steps(directory, commit)

        recorded = record_artifacts(directory, artifacts)
        if not verify_artifacts(directory, recorded):
            raise SourceError(f"{engine}: an artifact failed verification right after the build")
        config_hash = digest(config(directory))
        write_state(directory, {
            "engine": engine,
            "revision": revision,
            "commit": commit,
            "config": config_hash,
            "identity": digest({"engine": engine, "commit": commit, "config": config_hash}),
            "artifacts": recorded,
            "built_at": int(time.time()),
        })
        print(f"{engine}: {revision} built at {commit[:12]}")
