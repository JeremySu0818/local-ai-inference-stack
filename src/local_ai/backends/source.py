"""Source checkouts, version locks, cache layout and the build lifecycle, shared by every engine.

The stack builds llama.cpp, Basalt and Edge0 from their upstream Git repositories instead of
installing release artifacts.  One place owns that mechanism:

* **Versions** live in ``versions.env`` next to this module: a ``*_REVISION`` pin per engine —
  a release tag or a full commit hash, never a floating branch — and, for a tag pin, the
  ``*_COMMIT`` the tag was locked to when it was pinned.  Setup builds the locked commit:
  a fresh install, a cleared cache and a failed first build all resolve the same source,
  and a setup whose commit is already on disk needs no network at all.  A tag that moved
  upstream never changes a build silently; when setup does talk to upstream it says so.
* **Builds are isolated by identity.**  Every engine revision keeps its builds under
  ``sources/<engine>/<revision>/builds/<key>/``, where the key covers the upstream commit,
  the dependency revisions, every build setting that shapes the artifacts — including the
  CUDA toolkit, the compilers and the GPU architectures — and the local patches.  Settings
  that produce different artifacts never share a directory, and successful builds are kept
  (nothing is deleted automatically), so rollback is republishing an earlier key.
* **Publishing is atomic.**  A build directory records its artifact hashes in
  ``.stack/build.json``; only a build whose artifacts and dependency checks pass gets the
  revision's ``published.json`` pointer (one ``os.replace``).  Setup withdraws the pointer
  before it reworks a published build and republishes only after the new artifacts verify,
  so a build in progress, a failed one, an interrupted one or a corrupted one is never
  what the runtime picks up, and a failed rebuild leaves the last good build published.
  Build directories are never moved after the fact: CMake caches, venvs and RUNPATHs
  bake their absolute paths in, and the runtime follows the pointer to the canonical one.
* **Corruption is rebuilt, not re-blessed.**  Artifact hashes are compared against the
  stamp; a mismatch means the bytes are not what the build produced.  Incremental builds
  do not necessarily regenerate a corrupt-but-fresh-timestamped output, so the build
  directory is discarded and rebuilt from source — never re-hashed and stamped as-is.
* **Runtime** uses :func:`runtime_dir` and nothing else here: no network, no version
  resolution, no git.  It follows the published pointer; while the pinned revision has
  no build directory at all it falls back to the pre-source-build install directory of
  the same engine (migration and rollback), and otherwise names the directory setup
  would create, so a missing or withdrawn build fails loudly instead of serving
  something else.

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
import shutil
import subprocess
import sys
import time
from typing import Callable, Sequence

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

# For a tag pin, the versions.env key holding the commit the tag was locked to; a full
# commit-hash pin needs none (the pin is its own commit).
COMMIT_KEYS = {
    "llama_cpp": "LLAMA_CPP_COMMIT",
    "basalt": "BASALT_COMMIT",
    "edge0": "EDGE0_COMMIT",
    "edge0_ggml": "EDGE0_GGML_COMMIT",
}

# Install directories from before the source-build layout, kept on disk for rollback.  The
# runtime falls back to one only while the pinned revision has no build directory at all;
# the first ./setup.sh run against the new layout makes the table dormant.
LEGACY_DIRS = {
    "llama_cpp": "llama.cpp-v1.1.1",
    "edge0": "edge0-4a7964d",
    "basalt": "basalt-v0.7.1",
}

STATE_FILE = ".stack/build.json"
PUBLISHED_FILE = "published.json"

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


def resolve_pins(engine: str, revision: str | None = None) -> tuple[str, str]:
    """The (revision, commit) pair a build is identified by, without touching a checkout."""
    revision = revision if revision is not None else revision_of(engine)
    if FULL_HASH.match(revision):
        return revision, revision
    from .base import backend_versions

    commit_key = COMMIT_KEYS.get(engine)
    recorded = backend_versions().get(commit_key, "") if commit_key else ""
    if recorded:
        if not FULL_HASH.match(recorded):
            raise SourceError(
                f"{commit_key}={recorded!r} is not a full 40-character commit hash; the commit "
                f"a tag pin locks to must be recorded in full"
            )
        return revision, recorded
    commit = resolve_tag_commit(engine, revision)
    pin = f"{commit_key}={commit}" if commit_key else f"a {engine} *_COMMIT pin={commit}"
    print(
        f"{engine}: {revision} resolved to {commit}; record {pin} in versions.env "
        "to lock the source for fresh installs, cache clears and offline reuse",
        file=sys.stderr,
    )
    return revision, commit


def revision_dir(engine: str, revision: str | None = None) -> Path:
    """The directory one engine revision keeps its builds and its published pointer in."""
    revision = revision if revision is not None else revision_of(engine)
    return cache_root() / "sources" / engine / slug(revision)


def read_published(revision_dir: Path) -> dict | None:
    """The published pointer of a revision, or None when absent or not a usable record."""
    try:
        data = json.loads((revision_dir / PUBLISHED_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("key"), str) or not data["key"]:
        return None
    return data


def publish(revision_dir: Path, engine: str, revision: str, commit: str, key: str) -> None:
    """Point the revision at a verified build, atomically."""
    revision_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "engine": engine,
        "revision": revision,
        "commit": commit,
        "key": key,
        "published_at": int(time.time()),
    }
    temporary = revision_dir / f"{PUBLISHED_FILE}.tmp.{os.getpid()}"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, revision_dir / PUBLISHED_FILE)


def unpublish(revision_dir: Path) -> None:
    """Withdraw the pointer: nothing of this revision is served until the next publish."""
    try:
        (revision_dir / PUBLISHED_FILE).unlink()
    except FileNotFoundError:
        pass


def runtime_dir(engine: str) -> Path:
    """The directory the backend launches from: the published build, when there is one.

    No network, no resolution, no git — one small file and one existence check, so this
    runs inside the router's serve processes.  While the pinned revision has no build
    directory at all, the pre-source-build install directory of the engine serves (the
    migration and rollback path); once the revision has a directory, only its published
    build is served, and a revision without one reports its own path so a missing or
    withdrawn build fails loudly instead of silently running another version.
    """
    revision = revision_of(engine)
    rev_dir = revision_dir(engine, revision)
    published = read_published(rev_dir)
    if published is not None:
        candidate = rev_dir / "builds" / published["key"]
        if candidate.is_dir():
            return candidate
    if not rev_dir.exists():
        legacy = LEGACY_DIRS.get(engine)
        if legacy is not None and (cache_root() / legacy).is_dir():
            return cache_root() / legacy
    return rev_dir


# --------------------------------------------------------------------------- git plumbing


def _git_env() -> dict:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def git(directory: Path, *args: str, check: bool = True, local: bool = False) -> subprocess.CompletedProcess:
    """Run one git command in a repository, without a terminal prompt.

    ``local`` marks a pure check: lazy fetching is off, so a partial clone (the blobless
    checkouts this stack makes) can never answer a question about local state by
    quietly talking to the network.
    """
    env = _git_env()
    if local:
        env["GIT_NO_LAZY_FETCH"] = "1"
    done = subprocess.run(
        ["git", "-C", str(directory), "-c", "advice.detachedHead=false", *args],
        env=env,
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


def modified_tracked(directory: Path) -> set[str]:
    """Tracked paths whose worktree content differs from HEAD (local patches included).

    A status that cannot run is an error, not an empty set: no caller may read "no
    drift" from a check that never happened.
    """
    done = git(directory, "status", "--porcelain", "--untracked-files=no", check=False, local=True)
    if done.returncode != 0:
        raise SourceError(f"git status failed in {directory}: {(done.stderr or done.stdout).strip()}")
    paths = set()
    for line in done.stdout.splitlines():
        entry = line[3:]
        if " -> " in entry:
            entry = entry.rsplit(" -> ", 1)[1]
        paths.add(entry.strip('"'))
    return paths


def tree_matches(directory: Path, commit: str, dirty_allowed: Sequence[str]) -> bool:
    """HEAD at the commit, with only the expected patched files differing from it.

    A tree that cannot be inspected does not match: an unverifiable build is not a
    trusted one, and the rebuild path gets its chance to put things right.
    """
    if git_head(directory) != commit:
        return False
    try:
        return modified_tracked(directory) <= set(dirty_allowed)
    except SourceError:
        return False


def commit_present(directory: Path, commit: str) -> bool:
    """Whether the commit is in the local object store — answered without any network,
    even from a partial clone whose promisor would otherwise lazy-fetch it."""
    return git(directory, "cat-file", "-e", f"{commit}^{{commit}}", check=False, local=True).returncode == 0


def resolve_tag_commit(engine: str, revision: str) -> str:
    """The commit a tag points at upstream, asked of the remote with ls-remote.

    Only used for a tag pin whose commit is not recorded in versions.env.  A tag that
    does not exist is a pin error and fails at once; transport failures retry.
    """
    url = REPOSITORIES[engine]
    ref = f"refs/tags/{revision}"
    last: SourceError | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        # The trailing "*" makes ls-remote list the peeled line an annotated tag
        # carries too (an exact pattern would only match the tag object itself);
        # the loop below keeps only the two exact names.
        done = subprocess.run(
            ["git", "ls-remote", "--tags", url, f"{ref}*"],
            env=_git_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if done.returncode != 0:
            last = SourceError((done.stderr or done.stdout).strip())
            if attempt < RETRY_ATTEMPTS:
                print(
                    f"looking up {revision} in {url}: attempt {attempt}/{RETRY_ATTEMPTS} "
                    f"failed, retrying ({last})",
                    file=sys.stderr,
                )
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise SourceError(
                f"looking up tag {revision} in {url} failed after {RETRY_ATTEMPTS} attempts: {last}"
            )
        peeled = direct = None
        for line in done.stdout.splitlines():
            sha, _, name = line.partition("\t")
            if name == f"{ref}^{{}}":  # ls-remote's peeled-tag line, the commit itself
                peeled = sha
            elif name == ref:
                direct = sha
        if peeled or direct:
            return peeled or direct
        raise SourceError(
            f"tag {revision} is not in {url}: check {REVISION_KEYS.get(engine, 'the revision')} "
            "in versions.env (a tag or a full commit hash, never a branch)"
        )
    raise SourceError(f"looking up tag {revision} in {url} failed")  # unreachable


def local_tag_commit(directory: Path, revision: str) -> str | None:
    """What the fetched local refs say the tag points at, or None when it is not there."""
    done = git(directory, "rev-parse", "--verify", f"refs/tags/{revision}^{{commit}}", check=False)
    if done.returncode != 0:
        return None
    return done.stdout.strip() or None


def ensure_repo(directory: Path, engine: str, commit: str | None = None) -> bool:
    """A blobless clone of the engine's repository; True when the network was used.

    A clone that already holds ``commit`` is left alone — an installed build reuses its
    objects offline.  Anything else fetches from upstream (``--tags --force``: a tag that
    moved updates the local copy instead of being rejected), and a commit the clone
    missed is fetched by SHA.
    """
    url = REPOSITORIES[engine]
    if (directory / ".git").is_dir():
        if commit is not None and commit_present(directory, commit):
            return False
        _retry(f"fetching {url}", lambda: _fetch(directory))
        if commit is not None:
            _ensure_commit(directory, engine, commit)
        return True

    directory.parent.mkdir(parents=True, exist_ok=True)

    def clone():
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
    if commit is not None:
        _ensure_commit(directory, engine, commit)
    return True


def _fetch(directory: Path) -> None:
    done = git(directory, "fetch", "--tags", "--force", "origin", check=False)
    if done.returncode != 0:
        raise SourceError((done.stderr or done.stdout).strip())


def _fetch_sha(directory: Path, commit: str) -> None:
    done = git(directory, "fetch", "origin", commit, check=False)
    if done.returncode != 0:
        raise SourceError((done.stderr or done.stdout).strip())


def _ensure_commit(directory: Path, engine: str, commit: str) -> None:
    if commit_present(directory, commit):
        return
    _retry(f"fetching commit {commit} from {REPOSITORIES[engine]}", lambda: _fetch_sha(directory, commit))
    if not commit_present(directory, commit):
        raise SourceError(
            f"commit {commit} is not in {REPOSITORIES[engine]}: "
            f"check {COMMIT_KEYS.get(engine, 'the revision')} in versions.env"
        )


def prepare_tree(directory: Path, commit: str) -> None:
    """Detached HEAD at ``commit`` with pristine tracked files, so patches apply cleanly."""
    if git_head(directory) == commit and not modified_tracked(directory):
        return
    done = git(directory, "checkout", "--detach", "--force", commit, check=False)
    if done.returncode != 0:
        raise SourceError(f"checking out {commit[:12]} failed: {(done.stderr or done.stdout).strip()}")


# --------------------------------------------------------------------------- build lifecycle


def require_tools(tools: dict[str, str]) -> None:
    """Every entry must be on PATH; the message names the tool and how to get it."""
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


def _version_line(command: tuple[str, ...], pattern: str | None = None) -> str | None:
    """One identity line of a tool's --version, for the build identity."""
    if shutil.which(command[0]) is None:
        return None
    try:
        done = subprocess.run(
            [*command, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    if pattern:
        for line in lines:
            if pattern in line:
                return line
    return lines[0] if lines else None


def toolchain() -> dict[str, str | None]:
    """The compilers and the CUDA toolkit the artifacts are built with."""
    return {
        "cc": _version_line(("cc",)),
        "c++": _version_line(("c++",)),
        "nvcc": _version_line(("nvcc",), "release"),
    }


def toolchain_key() -> str:
    return digest(toolchain())


def run(cmd: list[str], *, cwd: Path | None = None, what: str) -> None:
    """Run one build command with its output on the terminal; a failure names the command."""
    print(f"==> {what}", flush=True)
    done = subprocess.run(cmd, cwd=cwd)
    if done.returncode != 0:
        raise SourceError(f"{what} failed (exit {done.returncode}): {shlex.join(cmd)}")


def local_shared_libraries(binary: Path, root: Path) -> tuple[str, ...]:
    """The shared libraries a built binary loads from inside the build tree.

    llama.cpp links its server against the libraries the build produces, found through a
    RUNPATH beside the binary; they are artifacts too and must be verified with it.
    """
    if shutil.which("ldd") is None:
        raise ToolError("Missing ldd, required to enumerate the shared libraries of the build.")
    done = subprocess.run(["ldd", str(binary)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        raise SourceError(f"ldd {binary} failed: {(done.stderr or done.stdout).strip()}")
    found = set()
    for line in done.stdout.splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[2].startswith("/"):
            continue
        path = Path(fields[2])
        if not path.is_file():
            continue
        try:
            found.add(str(path.resolve().relative_to(root.resolve())))
        except (ValueError, OSError):
            continue
    return tuple(sorted(found))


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


def record_artifacts(directory: Path, artifacts: Sequence[str]) -> dict:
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
    config: Callable[[], dict],
    steps: Callable[[Path, str], None],
    artifacts: Callable[[Path], Sequence[str]],
    revision: str | None = None,
    verify: Callable[[Path], bool] | None = None,
    dirty_allowed: tuple[str, ...] = (),
) -> None:
    """Resolve, check out, build, verify, stamp and publish one engine — or do nothing.

    ``config()`` returns the local inputs that shape the artifacts (dependency commits,
    build settings, environment, local patches); it never reads a checkout, so the build
    key — and with it the isolated build directory — is known before anything is cloned.
    ``steps(directory, commit)`` runs the engine's own build commands against a pristine
    detached checkout.  ``artifacts(directory)`` names the finished artifacts to verify
    and stamp.  ``verify(directory)`` checks what file hashes cannot (a working Python
    environment, sidecars), and ``dirty_allowed`` lists the tracked files the engine's
    local patches legitimately differ in.

    The lifecycle holds one lock per engine revision.  A trusted build republishes its
    pointer and returns without touching the network or the compiler.  Anything else
    rebuilds: a manifest that is gone or foreign, or artifacts that no longer verify,
    discards the build directory and rebuilds from source — corrupt bytes are never
    re-hashed and stamped; a drifted tree or broken dependencies reset and rebuild in
    place.  A published build being reworked loses its pointer first and gains it back
    only after the new artifacts verify, and a rebuild that fails leaves the previous
    published build — if any — exactly as it was.
    """
    require_tools(tools)
    revision, commit = resolve_pins(engine, revision)
    config_hash = digest(config())
    key = digest({
        "engine": engine,
        "commit": commit,
        "config": config_hash,
        "toolchain": toolchain_key(),
    })
    rev_dir = revision_dir(engine, revision)
    build_dir = rev_dir / "builds" / key

    with build_lock(engine, revision):
        state = read_state(build_dir)
        if (
            state is not None
            and state.get("revision") == revision
            and state.get("commit") == commit
            and state.get("config") == config_hash
            and state.get("artifacts")
            and verify_artifacts(build_dir, state["artifacts"])
            and tree_matches(build_dir, commit, dirty_allowed)
            and (verify is None or verify(build_dir))
        ):
            publish(rev_dir, engine, revision, commit, key)
            return

        # A rebuild is due.  Decide how untrusted the existing directory is.
        has_contents = build_dir.is_dir() and any(build_dir.iterdir())
        if not has_contents:
            discard = False
        elif state is None:
            discard = True  # an invalid or missing manifest certifies nothing
        elif state.get("commit") != commit:
            discard = True  # built for another upstream commit
        elif state.get("revision") != revision:
            discard = True
        elif not state.get("artifacts") or not verify_artifacts(build_dir, state["artifacts"]):
            # Artifacts missing or corrupted: rebuild from source.  Incremental builds
            # do not necessarily regenerate a corrupt output whose timestamp still
            # looks valid, so corrupt bytes are never re-hashed and stamped as truth.
            discard = True
        else:
            discard = False  # tree drifted, settings changed or dependencies broke:
            # reset and repair in place, restamping afterwards

        published = read_published(rev_dir)
        if published is not None and published.get("key") == key:
            unpublish(rev_dir)
            print(
                f"{engine}: withdrew the published pointer for build {key[:12]} while it is rebuilt",
                file=sys.stderr,
            )
        if discard:
            shutil.rmtree(build_dir)

        network = ensure_repo(build_dir, engine, commit)
        if network and not FULL_HASH.match(revision):
            current = local_tag_commit(build_dir, revision)
            if current is not None and current != commit:
                print(
                    f"{engine}: tag {revision} now points at {current[:12]} upstream, but the "
                    f"locked commit stays {commit[:12]}; change {REVISION_KEYS[engine]} and "
                    f"{COMMIT_KEYS[engine]} in versions.env to move",
                    file=sys.stderr,
                )

        prepare_tree(build_dir, commit)
        steps(build_dir, commit)

        recorded = record_artifacts(build_dir, tuple(artifacts(build_dir)))
        if not verify_artifacts(build_dir, recorded):
            raise SourceError(f"{engine}: an artifact failed verification right after the build")
        if verify is not None and not verify(build_dir):
            raise SourceError(f"{engine}: the runtime dependency check failed after the build")
        write_state(build_dir, {
            "engine": engine,
            "revision": revision,
            "commit": commit,
            "config": config_hash,
            "artifacts": recorded,
            "built_at": int(time.time()),
        })
        publish(rev_dir, engine, revision, commit, key)
        print(f"{engine}: {revision} built at {commit[:12]} (build {key[:12]})")
