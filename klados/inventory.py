"""Read Git's worktree registry, including linked checkouts outside the scan root."""

import os
import re
import stat
import subprocess
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, overload


class GitError(RuntimeError):
    pass


BaseInfo = tuple[str | None, str | None, str | None, str | None]
_InspectJob = tuple[Path, Path, BaseInfo, dict[str, str], bool, bool, bool]
_RepoRecord = tuple[Path, Path, Path, list[dict[str, str]]]

_SYNTHETIC_IDENTITY = {
    "GIT_AUTHOR_NAME": "klados",
    "GIT_AUTHOR_EMAIL": "klados@local",
    "GIT_COMMITTER_NAME": "klados",
    "GIT_COMMITTER_EMAIL": "klados@local",
}


@overload
def git(
    path: str | os.PathLike[str],
    *args: str,
    optional: Literal[False] = False,
    combine_output: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str: ...


@overload
def git(
    path: str | os.PathLike[str],
    *args: str,
    optional: Literal[True],
    combine_output: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str | None: ...


@overload
def git(
    path: str | os.PathLike[str],
    *args: str,
    optional: bool,
    combine_output: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str | None: ...


def git(
    path: str | os.PathLike[str],
    *args: str,
    optional: bool = False,
    combine_output: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_OPTIONAL_LOCKS="0",
        GIT_TERMINAL_PROMPT="0",
        GIT_NO_LAZY_FETCH="1",
        GIT_NO_REPLACE_OBJECTS="1",
        LC_ALL="C",
    )
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            [
                "git",
                "--no-pager",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.untrackedCache=false",
                "-c",
                "core.hooksPath=" + os.devnull,
                "-C",
                str(path),
                *args,
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except FileNotFoundError:
        raise GitError("Git is missing. Install Git and check PATH.") from None
    except subprocess.TimeoutExpired:
        raise GitError(f"Git timed out in {path}") from None
    if proc.returncode:
        if optional and proc.returncode in {1, 128}:
            return None
        raise GitError(f"git {args[0]} failed in {path} (exit {proc.returncode})")
    if combine_output:
        parts = [
            os.fsdecode(part.removesuffix(b"\n"))
            for part in (proc.stdout, proc.stderr)
            if part
        ]
        return "\n".join(parts)
    return os.fsdecode(proc.stdout.removesuffix(b"\n"))


def common(path: str | os.PathLike[str]) -> Path:
    value = git(path, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(value).resolve(strict=True)


def is_bare_repo(path: Path) -> bool:
    return (
        (path / "HEAD").is_file()
        and (path / "objects").is_dir()
        and ((path / "refs").is_dir() or (path / "worktrees").is_dir())
    )


def is_repo_dir(path: Path) -> bool:
    return (path / ".git").exists() or is_bare_repo(path)


def discover(root: Path, depth: int = 1) -> list[Path]:
    if depth < 1:
        raise GitError("Depth must be at least 1.")
    if not root.is_dir():
        raise GitError(f"Directory not found: {root}")
    if is_repo_dir(root) or git(root, "rev-parse", "--git-dir", optional=True):
        return [root]

    def walk(folder: Path, remaining: int) -> list[Path]:
        found: list[Path] = []
        for entry in sorted(folder.iterdir()):
            if entry.is_symlink() or not entry.is_dir() or entry.name == ".git":
                continue
            if is_repo_dir(entry):
                found.append(entry)
            elif remaining > 1:
                found.extend(walk(entry, remaining - 1))
        return found

    return walk(root, depth)


def records(value: str) -> Iterator[dict[str, str]]:
    for entry in value.rstrip("\0").split("\0\0"):
        fields: dict[str, str] = {}
        for line in entry.split("\0"):
            key, _, data = line.partition(" ")
            fields[key] = data
        if not fields.get("worktree"):
            raise GitError("Invalid Git worktree record")
        yield fields


def remote_branch_name(root: Path, ref: str) -> str | None:
    if not ref.startswith("refs/remotes/"):
        return None
    remotes = (git(root, "remote", optional=True) or "").splitlines()
    for name in sorted((r for r in remotes if r), key=len, reverse=True):
        prefix = f"refs/remotes/{name}/"
        if ref.startswith(prefix):
            return ref.removeprefix(prefix)
    return ref.removeprefix("refs/remotes/").partition("/")[2] or None


def base_ref(root: Path, requested: str | None) -> BaseInfo:
    if requested:
        choices = (
            [requested]
            if requested.startswith("refs/")
            else ["refs/heads/" + requested, "refs/remotes/" + requested]
        )
    else:
        remote = git(
            root, "symbolic-ref", "-q", "refs/remotes/origin/HEAD", optional=True
        )
        choices = [remote] if remote else ["refs/heads/main", "refs/heads/master"]
    found: list[tuple[str, str]] = []
    for ref in choices:
        if (
            not ref.startswith(("refs/heads/", "refs/remotes/"))
            or git(root, "check-ref-format", ref, optional=True) is None
        ):
            continue
        sha = git(
            root, "rev-parse", "--verify", "--quiet", ref + "^{commit}", optional=True
        )
        if sha:
            found.append((ref, sha))
    if len(found) == 1:
        ref, sha = found[0]
        return ref, sha, remote_branch_name(root, ref), None
    return None, None, None, "ambiguous base" if len(found) > 1 else "no base"


@dataclass
class Tree:
    repo: str
    path: str
    branch: str
    head: str
    base: str | None
    base_sha: str | None
    created: int | None = None
    last: int | None = None
    ahead: int | None = None
    behind: int | None = None
    staged: int = 0
    modified: int = 0
    untracked: int = 0
    ignored: int = 0
    blockers: list[str] = field(default_factory=list)
    merged: bool | None = None
    squash_merged: bool | None = None
    candidate: bool = False
    primary: bool = False

    upstream: str | None = None
    upstream_gone: bool | None = None
    upstream_ahead: int | None = None
    upstream_behind: int | None = None
    lock_reason: str | None = None
    prunable_reason: str | None = None
    size_bytes: int | None = None


@dataclass
class PruneEntry:
    repo: str
    entry: str
    metadata_path: str
    reason: str
    path: str | None = None
    branch: str | None = None


def local_upstreams(trees: Sequence[Tree]) -> None:
    """Fill tracking fields separately from cleanup inspection; never fetch."""
    by_repo: dict[str, dict[tuple[str, str], Tree]] = {}
    for tree in trees:
        if "detached" not in tree.blockers and tree.head.strip("0"):
            by_repo.setdefault(tree.repo, {})[
                (f"refs/heads/{tree.branch}", tree.head)
            ] = tree
    for repo, wanted in by_repo.items():
        try:
            output = git(
                repo,
                "for-each-ref",
                "--format=%(refname)%00%(objectname)%00%(upstream:short)%00%(upstream:track)",
                "refs/heads/",
            )
        except GitError:
            # Optional display data is not evidence about cleanup eligibility.
            continue
        for row in output.split("\n"):
            fields = row.split("\0")
            if len(fields) != 4:
                continue
            branch, head, upstream, track = fields
            matched = wanted.get((branch, head))
            if matched is None or not upstream:
                continue
            match = re.fullmatch(
                r"\[(?:ahead (\d+)(?:, behind (\d+))?|behind (\d+))\]", track
            )
            if track not in ("", "[gone]") and not match:
                continue
            matched.upstream = upstream
            matched.upstream_gone = track == "[gone]"
            if not matched.upstream_gone:
                ahead, behind_after_ahead, behind_only = (
                    match.groups() if match else (None, None, None)
                )
                matched.upstream_ahead = int(ahead or 0)
                matched.upstream_behind = int(behind_after_ahead or behind_only or 0)


def head_times(metadata: Path) -> tuple[int | None, int | None]:
    # The oldest retained HEAD log entry is an estimate, never a branch commit date.
    log = metadata / "logs" / "HEAD"
    if not log.is_file():
        return None, None

    def stamp(line: bytes) -> int | None:
        match = re.search(rb" (\d+) [+-]\d{4}$", line.partition(b"\t")[0])
        return int(match[1]) if match else None

    with log.open("rb") as f:
        first = f.readline()
        end = os.fstat(f.fileno()).st_size
        size = 8192
        # A tail without a preceding newline may start in the middle of an entry.
        while True:
            start = max(0, end - size)
            f.seek(start)
            _, separator, last = f.read(size).rstrip(b" \t\r\n").rpartition(b"\n")
            if separator or start == 0:
                return stamp(first), stamp(last)
            size *= 2


def _all_cherry_applied(output: str | None) -> bool:
    if not output:
        return False
    lines = [line for line in output.splitlines() if line]
    return bool(lines) and all(line.startswith("- ") for line in lines)


def _is_squash_merged(root: Path, base_sha: str, head: str) -> bool | None:
    """Detect cherry-picked, rebased, or squash-merged changes without mutating refs."""
    try:
        if _all_cherry_applied(git(root, "cherry", base_sha, head, optional=True)):
            return True
        ancestor = git(root, "merge-base", base_sha, head, optional=True)
        if not ancestor:
            return False
        squash = git(
            root,
            "commit-tree",
            f"{head}^{{tree}}",
            "-p",
            ancestor,
            "-m",
            "klados squash check",
            extra_env=_SYNTHETIC_IDENTITY,
        )
        return _all_cherry_applied(git(root, "cherry", base_sha, squash, optional=True))
    except GitError:
        return None


def _directory_size_bytes(path: Path) -> int | None:
    """Walk path without following symlinks or crossing mount points."""
    root_stat = os.lstat(path)
    if stat.S_ISLNK(root_stat.st_mode):
        return None
    root_dev = root_stat.st_dev
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    stack: list[Path] = [path]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                if entry.is_symlink():
                    continue
                # Windows DirEntry.stat() returns zero for device, inode and link count.
                st = os.lstat(entry.path)
                if stat.S_ISLNK(st.st_mode):
                    continue
                if st.st_dev != root_dev or os.path.ismount(entry.path):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    stack.append(Path(entry.path))
                elif stat.S_ISREG(st.st_mode):
                    if st.st_nlink > 1 and st.st_ino:
                        key = (st.st_dev, st.st_ino)
                        if key in seen_inodes:
                            continue
                        seen_inodes.add(key)
                    total += st.st_size
    return total


def inspect(
    root: Path,
    registry: Path,
    base: BaseInfo,
    record: dict[str, str],
    primary: bool,
    check_squash: bool = False,
    measure_size: bool = False,
) -> Tree:
    path = Path(record["worktree"])
    ref = record.get("branch", "")
    base_name, base_sha, base_branch, base_blocker = base
    tree = Tree(
        str(root),
        str(path),
        ref.removeprefix("refs/heads/") or "(detached)",
        record.get("HEAD", ""),
        base_name,
        base_sha,
        primary=primary,
        lock_reason=record.get("locked") or None,
        prunable_reason=record.get("prunable") or None,
    )
    reasons = tree.blockers
    if primary:
        reasons.append("primary")
    for flag in ("bare", "locked", "prunable"):
        if flag in record:
            reasons.append(flag)
    if not ref:
        reasons.append("detached")
    if base_blocker:
        reasons.append(base_blocker)
    elif ref == tree.base or (ref and base_branch and tree.branch == base_branch):
        reasons.append("base")
    if "bare" in record:
        return tree
    if not path.is_dir():
        reasons.append("missing")
        return tree
    try:
        metadata = Path(git(path, "rev-parse", "--absolute-git-dir"))
        if (
            path.is_symlink()
            or not (path / ".git").exists()
            or common(path) != registry
            or (
                not primary
                and (
                    metadata.resolve().parent != registry / "worktrees"
                    or (
                        metadata
                        / os.fsdecode(
                            (metadata / "gitdir").read_bytes().removesuffix(b"\n")
                        )
                    ).resolve()
                    != (path / ".git").resolve()
                )
            )
        ):
            reasons.append("mismatched checkout")
            return tree
        tree.created, tree.last = head_times(metadata)
        if tree.created is None:
            birth = getattr(metadata.stat(), "st_birthtime", None)
            if isinstance(birth, (int, float)) and birth:
                tree.created = int(birth)
        if tree.head and tree.head.strip("0"):
            if tree.last is None:
                tree.last = max(
                    tree.created or 0,
                    int(git(path, "show", "-s", "--format=%ct", tree.head)),
                )
            if tree.base_sha:
                counts = git(
                    root,
                    "rev-list",
                    "--left-right",
                    "--count",
                    tree.base_sha + "..." + tree.head,
                    "--",
                )
                tree.behind, tree.ahead = map(int, counts.split())
                tree.merged = tree.ahead == 0
                if not tree.merged:
                    reasons.append("unmerged")
        else:
            reasons.append("unborn")
        if any(
            (metadata / name).exists()
            for name in (
                "MERGE_HEAD",
                "CHERRY_PICK_HEAD",
                "REVERT_HEAD",
                "rebase-merge",
                "rebase-apply",
                "sequencer",
                "BISECT_START",
                "index.lock",
            )
        ):
            reasons.append("operation")
        status = git(
            path,
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=all",
            "--ignored=matching",
            "--ignore-submodules=none",
        )
        for item in status.split("\0"):
            if not item:
                continue
            if item.startswith("??"):
                tree.untracked += 1
            elif item.startswith("!!"):
                tree.ignored += 1
            else:
                tree.staged += item[0] != " "
                tree.modified += item[1] != " "
        if tree.staged or tree.modified:
            reasons.append("changes")
        if tree.untracked:
            reasons.append("untracked")
        if tree.ignored:
            reasons.append("ignored")
        if (
            check_squash
            and tree.merged is False
            and tree.base_sha
            and "detached" not in reasons
            and "operation" not in reasons
            and not (tree.staged or tree.modified or tree.untracked or tree.ignored)
        ):
            tree.squash_merged = _is_squash_merged(root, tree.base_sha, tree.head)
        if not reasons:
            if (metadata / "logs" / "refs").exists() or (
                metadata / "refs" / "worktree"
            ).exists():
                reasons.append("local refs")
            if (metadata / "config.worktree").exists():
                reasons.append("local config")
            if (registry / "info" / "grafts").exists():
                reasons.append("grafts")
            files = git(path, "ls-files", "-v", "--stage", "-z")
            if any(
                line
                and (
                    not line.startswith("H ")
                    or line.startswith(("H 160000 ", "H 120000 "))
                )
                for line in files.split("\0")
            ):
                reasons.append("special index")
            if os.path.ismount(path):
                reasons.append("mount")
            cwd = Path.cwd().resolve()
            if path.resolve() in (cwd, *cwd.parents):
                reasons.append("in use here")
        if measure_size:
            tree.size_bytes = _directory_size_bytes(path)
    except (OSError, GitError, ValueError):
        reasons.append("inspection failed")
    tree.candidate = tree.merged is True and not reasons
    return tree


def _discover_repos(
    roots: Sequence[Path], depth: int = 1
) -> tuple[list[_RepoRecord], list[str]]:
    errors: list[str] = []
    repos: list[_RepoRecord] = []
    seen: set[Path] = set()
    for directory in (
        directory for root in roots for directory in discover(root, depth)
    ):
        try:
            registry = common(directory)
            if registry in seen:
                continue
            entries = list(
                records(git(directory, "worktree", "list", "--porcelain", "-z"))
            )
            main = Path(entries[0]["worktree"])
            seen.add(registry)
            repos.append((directory, main, registry, entries))
        except (OSError, GitError) as exc:
            errors.append(str(exc))
    return repos, errors


def _prune_target_path(metadata_dir: Path) -> str | None:
    """Return the checkout path recorded in a worktree metadata gitdir file."""
    try:
        raw = os.fsdecode((metadata_dir / "gitdir").read_bytes().rstrip(b"\r\n"))
    except OSError:
        return None
    if not raw:
        return None
    target = Path(raw)
    if not target.is_absolute():
        target = Path(os.path.normpath(str(metadata_dir / target)))
    if target.name == ".git":
        return str(target.parent)
    return str(target)


def _prune_branch(metadata_dir: Path) -> str | None:
    """Return the branch name or detached marker from a metadata HEAD file."""
    try:
        raw = os.fsdecode((metadata_dir / "HEAD").read_bytes().rstrip(b"\r\n"))
    except OSError:
        return None
    if raw.startswith("ref: "):
        ref = raw.removeprefix("ref: ").strip()
        return ref.removeprefix("refs/heads/") or None
    if raw:
        return "(detached)"
    return None


def prune_entries_for_repo(main: Path, registry: Path) -> list[PruneEntry]:
    """Collect read-only git worktree prune --dry-run --verbose entries."""
    output = git(
        main,
        "worktree",
        "prune",
        "--dry-run",
        "--verbose",
        combine_output=True,
    )
    found: list[PruneEntry] = []
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith("Removing "):
            continue
        body = line.removeprefix("Removing ")
        entry, sep, reason = body.partition(": ")
        if not sep:
            entry, reason = body, ""
        metadata_dir = registry / entry
        found.append(
            PruneEntry(
                repo=str(main),
                entry=entry,
                metadata_path=str(metadata_dir),
                reason=reason,
                path=_prune_target_path(metadata_dir),
                branch=_prune_branch(metadata_dir),
            )
        )
    return found


def prune_preview(root: Path, depth: int = 1) -> tuple[list[PruneEntry], list[str]]:
    return prune_preview_many([root], depth)


def prune_preview_many(
    roots: Sequence[Path], depth: int = 1
) -> tuple[list[PruneEntry], list[str]]:
    """Collect read-only prune-preview entries across all discovered repositories."""
    repos, errors = _discover_repos(roots, depth)
    entries: list[PruneEntry] = []
    for _, main, registry, _ in repos:
        try:
            entries.extend(prune_entries_for_repo(main, registry))
        except (OSError, GitError) as exc:
            errors.append(str(exc))
    return entries, errors


def _inspect_job(job: _InspectJob) -> Tree:
    return inspect(*job)


def scan(
    root: Path,
    requested: str | None = None,
    linked: bool = False,
    depth: int = 1,
    check_squash: bool = False,
    measure_size: bool = False,
) -> tuple[list[Tree], list[str]]:
    return scan_many(
        [root],
        requested,
        linked,
        depth,
        check_squash=check_squash,
        measure_size=measure_size,
    )


def scan_many(
    roots: Sequence[Path],
    requested: str | None = None,
    linked: bool = False,
    depth: int = 1,
    check_squash: bool = False,
    measure_size: bool = False,
) -> tuple[list[Tree], list[str]]:
    repos, errors = _discover_repos(roots, depth)
    jobs: list[_InspectJob] = []
    for directory, main, registry, entries in repos:
        try:
            base = base_ref(directory, requested)
            jobs.extend(
                (main, registry, base, entry, i == 0, check_squash, measure_size)
                for i, entry in enumerate(entries)
                if i or not linked
            )
        except (OSError, GitError) as exc:
            errors.append(str(exc))
    with ThreadPoolExecutor(max_workers=6) as pool:
        trees = list(pool.map(_inspect_job, jobs))
    for t in trees:
        if "inspection failed" in t.blockers or "mismatched checkout" in t.blockers:
            errors.append(f"Incomplete inspection of {t.path}")
    return trees, errors
