"""Klados command line."""

import csv
import io
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from enum import StrEnum
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from unicodedata import category

import typer
from rich import box
from rich.console import Console
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from . import __version__
from .inventory import (
    GitError,
    PruneEntry,
    Tree,
    git,
    local_upstreams,
    prune_preview_many,
    scan,
    scan_many,
)

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


class SortKey(StrEnum):
    age = "age"
    ahead = "ahead"
    behind = "behind"
    branch = "branch"
    repo = "repo"
    files = "files"
    created = "created"


_UNKNOWN_FILES_BLOCKERS = (
    "missing",
    "inspection failed",
    "bare",
    "mismatched checkout",
)


def _sort_value(tree: Tree, sort_by: SortKey, now: int) -> int | tuple[str, str] | None:
    if sort_by is SortKey.age:
        return None if tree.last is None else now - tree.last
    if sort_by is SortKey.ahead:
        return tree.ahead
    if sort_by is SortKey.behind:
        return tree.behind
    if sort_by is SortKey.branch:
        return (tree.branch.casefold(), tree.branch)
    if sort_by is SortKey.repo:
        return (Path(tree.repo).name.casefold(), tree.repo)
    if sort_by is SortKey.files:
        if any(k in tree.blockers for k in _UNKNOWN_FILES_BLOCKERS):
            return None
        return tree.staged + tree.modified + tree.untracked + tree.ignored
    return tree.created


def _tree_tie_key(tree: Tree) -> tuple[str, str, str, str, str]:
    return (
        Path(tree.repo).name.casefold(),
        tree.repo,
        tree.branch.casefold(),
        tree.branch,
        tree.path,
    )


def sort_trees(
    trees: Sequence[Tree], sort_by: SortKey | None, reverse: bool, now: int
) -> list[Tree]:
    """Order worktrees deterministically, keeping unknown values last."""
    if sort_by is None:
        return list(reversed(trees)) if reverse else list(trees)
    ordered = sorted(trees, key=_tree_tie_key)
    present: list[tuple[Any, Tree]] = []
    missing: list[Tree] = []
    for tree in ordered:
        value = _sort_value(tree, sort_by, now)
        if value is None:
            missing.append(tree)
        else:
            present.append((value, tree))
    present.sort(key=lambda item: item[0], reverse=reverse)
    return [tree for _, tree in present] + missing


def literal(value: object) -> str:
    return "".join(
        c if category(c) not in ("Cc", "Cf", "Cs") else "?" for c in str(value)
    )


def age(stamp: int | None, now: int) -> str:
    if stamp is None:
        return "—"
    seconds = max(0, now - stamp)
    for unit, n in [("d", 86400), ("h", 3600), ("m", 60)]:
        if seconds >= n:
            return f"{int(seconds // n)}{unit}"
    return "now"


def date(stamp: int | None) -> str:
    return datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d") if stamp else "—"


def _blocker_labels(tree: Tree) -> list[str]:
    if not tree.squash_merged:
        return tree.blockers
    return ["squash-merged (review)" if b == "unmerged" else b for b in tree.blockers]


def reason_text(tree: Tree) -> str:
    if tree.candidate:
        return "candidate"
    if tree.primary and "inspection failed" not in tree.blockers:
        return "primary"
    return ", ".join(_blocker_labels(tree))


def reason(tree: Tree) -> Text:
    if tree.candidate:
        return Text("candidate", "bold green")
    if tree.primary and "inspection failed" not in tree.blockers:
        return Text("primary", "dim")
    labels = _blocker_labels(tree)
    style = "cyan" if labels == ["squash-merged (review)"] else "yellow"
    return Text(", ".join(labels), style)


def changes(t: Tree) -> str:
    labels = [("S", t.staged), ("M", t.modified), ("?", t.untracked), ("!", t.ignored)]
    if any(k in t.blockers for k in _UNKNOWN_FILES_BLOCKERS):
        return "—"
    return " ".join(f"{k}{v}" for k, v in labels if v) or "clean"


def format_size(size_bytes: int | None) -> str:
    """Format a byte count using binary IEC units."""
    if size_bytes is None:
        return "—"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KiB", "MiB", "GiB"):
        value /= 1024.0
        if value < 1024 or unit == "GiB":
            return (
                f"{value:.1f} {unit}" if value < 1024 else f"{value / 1024.0:.1f} TiB"
            )
    return f"{value:.1f} TiB"


def stats(
    trees: Sequence[Tree], now: int, days: int, measure_size: bool = False
) -> dict[str, int]:
    result = {
        "repositories": len({t.repo for t in trees}),
        "worktrees": len(trees),
        "merged": sum(t.merged is True for t in trees),
        "unmerged": sum(t.merged is False for t in trees),
        "candidates": sum(t.candidate for t in trees),
        "changed": sum(bool(t.modified or t.staged or t.untracked) for t in trees),
        "stale": sum(
            t.last is not None and now - t.last >= days * 86400 for t in trees
        ),
    }
    if measure_size:
        result["size_bytes"] = sum(
            t.size_bytes for t in trees if t.size_bytes is not None
        )
        result["reclaimable_bytes"] = sum(
            t.size_bytes for t in trees if t.candidate and t.size_bytes is not None
        )
    return result


def _strip_control_chars(value: object) -> str:
    return "".join(c for c in str(value) if category(c) not in ("Cc", "Cf", "Cs"))


def _csv_cell(value: object) -> str:
    if value is None:
        return ""
    cleaned = _strip_control_chars(value)
    if cleaned.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + cleaned
    return cleaned


def _markdown_cell(value: object) -> str:
    return _strip_control_chars(value).replace("\\", "\\\\").replace("|", "\\|")


def _base_name(tree: Tree) -> str:
    return (
        (tree.base or "unknown")
        .removeprefix("refs/heads/")
        .removeprefix("refs/remotes/")
    )


def _upstream_text(tree: Tree) -> str:
    if tree.upstream is None:
        return ""
    if tree.upstream_gone:
        return f"{tree.upstream} [gone]"
    return (
        f"{tree.upstream} ({tree.upstream_ahead} ahead / {tree.upstream_behind} behind)"
    )


def render_paths(trees: Sequence[Tree]) -> str:
    return "\n".join(literal(t.path) for t in trees)


def render_csv(trees: Sequence[Tree]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "repo",
            "path",
            "branch",
            "head",
            "base",
            "created",
            "last",
            "ahead",
            "behind",
            "staged",
            "modified",
            "untracked",
            "ignored",
            "merged",
            "squash_merged",
            "candidate",
            "primary",
            "blockers",
            "upstream",
            "upstream_gone",
            "upstream_ahead",
            "upstream_behind",
            "lock_reason",
            "prunable_reason",
            "size_bytes",
        ]
    )
    for t in trees:
        row = [
            t.repo,
            t.path,
            t.branch,
            t.head,
            t.base,
            "" if t.created is None else date(t.created),
            "" if t.last is None else date(t.last),
            t.ahead,
            t.behind,
            t.staged,
            t.modified,
            t.untracked,
            t.ignored,
            "" if t.merged is None else ("true" if t.merged else "false"),
            "" if t.squash_merged is None else ("true" if t.squash_merged else "false"),
            "true" if t.candidate else "false",
            "true" if t.primary else "false",
            "; ".join(t.blockers),
            t.upstream,
            "" if t.upstream_gone is None else ("true" if t.upstream_gone else "false"),
            t.upstream_ahead,
            t.upstream_behind,
            t.lock_reason,
            t.prunable_reason,
            t.size_bytes,
        ]
        writer.writerow([_csv_cell(v) for v in row])
    return buf.getvalue().rstrip("\n")


def render_markdown(
    trees: Sequence[Tree],
    now: int,
    detail: bool = False,
    measure_size: bool = False,
) -> str:
    headers = [
        "Project",
        "Branch",
        "Created",
        "HEAD",
        "Ahead / Behind",
        "Merged",
        "Files",
    ]
    if measure_size:
        headers.append("Size")
    headers.append("Review")
    if detail:
        headers.extend(["Path", "Commit", "Base", "Upstream", "Lock", "Prunable"])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for t in trees:
        merged_str = "yes" if t.merged else ("no" if t.merged is False else "—")
        ahead_behind = f"{t.ahead} / {t.behind}" if t.ahead is not None else "—"
        cells = [
            Path(t.repo).name,
            t.branch,
            date(t.created),
            age(t.last, now),
            ahead_behind,
            merged_str,
            changes(t),
        ]
        if measure_size:
            cells.append(format_size(t.size_bytes))
        cells.append(reason_text(t))
        if detail:
            cells.extend(
                [
                    t.path,
                    t.head[:9],
                    _base_name(t),
                    _upstream_text(t) or "—",
                    t.lock_reason or "—",
                    t.prunable_reason or "—",
                ]
            )
        lines.append("| " + " | ".join(_markdown_cell(c) for c in cells) + " |")
    return "\n".join(lines)


def _render_prune_entries(c: Console, prune_entries: Sequence[PruneEntry]) -> None:
    for p in prune_entries:
        c.print(
            Text.assemble(
                ("  " + literal(Path(p.repo).name), "bold"),
                ("  " + literal(p.metadata_path), "cyan"),
            )
        )
        target_info = (
            f"missing path {literal(p.path)}" if p.path else "missing gitdir target"
        )
        branch_info = f"branch {literal(p.branch)}  ·  " if p.branch else ""
        c.print(
            Text(
                f"  {branch_info}{target_info}  ·  {literal(p.reason or 'prunable')}",
                style="dim",
            )
        )


def render_prune_preview(
    c: Console, prune_entries: Sequence[PruneEntry], repo_count: int
) -> None:
    c.print()
    c.print(
        Text.assemble(
            ("  klados", "bold cyan"),
            ("  /  ", "dim"),
            ("prune preview", "bold"),
            (
                f"    {repo_count} repo{'s' if repo_count != 1 else ''}  ·  {len(prune_entries)} entr{'y' if len(prune_entries) == 1 else 'ies'}",
                "dim",
            ),
        )
    )
    c.print(Rule(style="dim"))
    if not prune_entries:
        c.print("  No prunable worktree entries.", style="dim")
    else:
        table = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            header_style="dim",
            border_style="dim",
            padding=(0, 1),
            collapse_padding=True,
        )
        for col in ("Project", "Record", "Branch", "Reason"):
            table.add_column(col, overflow="fold")
        for p in prune_entries:
            table.add_row(
                Text(literal(Path(p.repo).name), "bold"),
                Text(literal(p.entry), "cyan"),
                literal(p.branch) if p.branch else "—",
                literal(p.reason or "prunable"),
            )
        c.print(table)
        _render_prune_entries(c, prune_entries)
    c.print(Rule(style="dim"))
    c.print("  Preview only · nothing pruned", style="dim")
    c.print()


def render(
    c: Console,
    trees: Sequence[Tree],
    now: int,
    days: int = 30,
    detail: bool = False,
    summary: bool = False,
    preview: bool = False,
    prune_entries: Sequence[PruneEntry] | None = None,
    measure_size: bool = False,
) -> None:
    s = stats(trees, now, days, measure_size=measure_size)
    c.print()
    c.print(
        Text.assemble(
            ("  klados", "bold cyan"),
            ("  /  ", "dim"),
            ("cleanup preview" if preview else "worktree inventory", "bold"),
            (
                f"    {s['repositories']} repo{'s' if s['repositories'] != 1 else ''}  ·  {len(trees)} tree{'s' if len(trees) != 1 else ''}",
                "dim",
            ),
        )
    )
    c.print(Rule(style="dim"))
    header_parts: list[str | tuple[str, str]] = [
        ("  " + str(s["candidates"]), "bold green"),
        " candidates    ",
        (str(s["merged"]), "bold cyan"),
        " merged    ",
        (str(s["changed"]), "bold yellow"),
        " changed    ",
        (str(s["stale"]), "bold"),
        f" quiet {days}d+",
    ]
    if measure_size:
        header_parts.extend(
            [
                "    ",
                (format_size(s["reclaimable_bytes"]), "bold green"),
                " reclaimable",
            ]
        )
    c.print(Text.assemble(*header_parts))
    if not trees:
        c.print("  No matching worktrees.", style="dim")
    elif summary:
        summary_table = Table(
            box=box.SIMPLE_HEAD, expand=True, header_style="dim", border_style="dim"
        )
        keys = ["worktrees", "merged", "unmerged", "changed", "stale", "candidates"]
        labels = [
            "Project",
            "Trees",
            "Merged",
            "Ahead",
            "Changed",
            "Quiet",
            "Candidates",
        ]
        if measure_size:
            labels.append("Size")
        for label in labels:
            summary_table.add_column(
                label, justify="left" if label == "Project" else "right"
            )
        for repo in dict.fromkeys(t.repo for t in trees):
            repo_trees = [r for r in trees if r.repo == repo]
            counts = stats(repo_trees, now, days, measure_size=measure_size)
            row: list[str | Text] = [Text(literal(Path(repo).name), style="bold")]
            row.extend(str(counts[k]) for k in keys)
            if measure_size:
                known = [r.size_bytes for r in repo_trees if r.size_bytes is not None]
                row.append(format_size(sum(known) if known else None))
            summary_table.add_row(*row)
        c.print(summary_table)
        blockers = Counter(b for tree in trees for b in tree.blockers)
        if blockers:
            c.print("  Reasons to keep", style="bold")
            for k, v in blockers.most_common():
                c.print(
                    Text.assemble(
                        (f"  {k:<20}", "dim"), ("━" * min(v, 32), "cyan"), f"  {v}"
                    )
                )
    else:
        wide = c.width >= 86
        table = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            header_style="dim",
            border_style="dim",
            padding=(0, 1),
            collapse_padding=True,
        )
        for col in (
            ["Project", "Branch"]
            + (["Created ≈", "HEAD", "↑ / ↓"] if wide else [])
            + ["Merged", "Files"]
            + (["Size"] if measure_size else [])
            + ["Review"]
        ):
            table.add_column(
                col,
                justify="right" if col == "Size" else "left",
                overflow="fold",
            )
        for t in trees:
            merged = (
                Text("yes", "green")
                if t.merged
                else Text("no" if t.merged is False else "—", "dim")
            )
            extra = (
                [
                    date(t.created),
                    age(t.last, now),
                    f"{t.ahead} / {t.behind}" if t.ahead is not None else "—",
                ]
                if wide
                else []
            )
            size_cell = [format_size(t.size_bytes)] if measure_size else []
            table.add_row(
                Text(literal(Path(t.repo).name), "bold"),
                Text(literal(t.branch), "cyan"),
                *extra,
                merged,
                changes(t),
                *size_cell,
                reason(t),
            )
        c.print(table)
        if detail or preview:
            for t in trees:
                base = (
                    (t.base or "unknown")
                    .removeprefix("refs/heads/")
                    .removeprefix("refs/remotes/")
                )
                c.print(
                    Text.assemble(
                        ("  " + literal(t.branch), "bold cyan"),
                        ("  " + literal(t.path), ""),
                    )
                )
                size_detail = (
                    f"  ·  size {format_size(t.size_bytes)}" if measure_size else ""
                )
                c.print(
                    Text(
                        f"  {t.head[:9]}  ·  base {literal(base)}  ·  created ≈ {date(t.created)}  ·  last HEAD {date(t.last)}{size_detail}",
                        style="dim",
                    )
                )
                if detail and t.upstream is not None:
                    track = (
                        "[gone]"
                        if t.upstream_gone
                        else f"{t.upstream_ahead} ahead / {t.upstream_behind} behind"
                    )
                    c.print(
                        Text(
                            f"  local upstream {literal(t.upstream)}  ·  {track}",
                            style="dim",
                        )
                    )
                if detail and t.lock_reason is not None:
                    c.print(
                        Text(
                            f"  locked  ·  {literal(t.lock_reason)}",
                            style="dim",
                        )
                    )
                if detail and t.prunable_reason is not None:
                    c.print(
                        Text(
                            f"  prunable  ·  {literal(t.prunable_reason)}",
                            style="dim",
                        )
                    )
                if not wide and t.ahead is not None:
                    c.print(f"  {t.ahead} ahead  ·  {t.behind} behind", style="dim")
        elif trees:
            bases = sorted(
                {
                    (t.base or "unknown")
                    .removeprefix("refs/heads/")
                    .removeprefix("refs/remotes/")
                    for t in trees
                }
            )
            c.print(
                Text(
                    "  Base · "
                    + literal(", ".join(bases))
                    + "    S staged   M modified   ? untracked   ! ignored",
                    style="dim",
                )
            )
    if preview and prune_entries:
        c.print()
        c.print(
            "  Prunable registry entries (git worktree prune --dry-run --verbose)",
            style="bold",
        )
        _render_prune_entries(c, prune_entries)
    c.print(Rule(style="dim"))
    c.print(
        "  Preview only · nothing removed"
        if preview
        else "  Read only  ·  --details for paths  ·  --clean to preview",
        style="dim",
    )
    c.print()


def check_contents(path: Path) -> None:
    """Git can overlook empty directories or inaccessible, ignored content."""
    tracked = {item for item in git(path, "ls-files", "-z").split("\0") if item}

    def fail(error: OSError) -> None:
        raise error

    for root, dirs, files in os.walk(path, onerror=fail):
        folder = Path(root)
        if folder != path and not dirs and not files:
            raise GitError("Refusing removal with empty directories.")
        entries = set(files)
        for name in dirs + files:
            entry = folder / name
            relative = entry.relative_to(path).as_posix()
            if entry.is_symlink() or os.path.ismount(entry):
                raise GitError("Refusing removal with symlinks or mount points.")
            if name in entries and relative != ".git" and relative not in tracked:
                raise GitError("Extra files found. Review again.")


def remove(target: Path, trees: Sequence[Tree], base: str | None) -> None:
    if target.is_symlink():
        raise GitError("Refusing removal through a symlink.")
    # Windows normalizes "missing/.." before checking the filesystem.
    # Check the directory before each parent traversal independently.
    if not target.is_dir() or any(
        part.name == ".." and not part.parent.is_dir()
        for part in (target, *target.parents)
    ):
        raise GitError("Removal requires an existing directory.")
    path = (
        target.resolve(strict=True)
        if target.name in ("", ".", "..")
        else target.parent.resolve(strict=True) / target.name
    )
    if path.is_symlink():
        raise GitError("Refusing removal through a symlink.")
    match = [t for t in trees if Path(t.path).resolve() == path and t.candidate]
    if len(match) != 1 or not sys.stdin.isatty() or not sys.stdout.isatty():
        raise GitError(
            "Removal needs one exact candidate path and an interactive terminal."
        )
    chosen = match[0]
    if literal(path) != str(path):
        raise GitError("Cannot confirm a path containing control characters.")
    print(f"Remove {path} at {chosen.head[:12]}? The branch will remain.")
    if input("Type the full path to confirm: ") != str(path):
        raise GitError("Cancelled.")
    fresh, errors = scan(Path(chosen.repo), base)
    if errors or chosen not in fresh:
        raise GitError("Worktree or base changed. Review again.")
    check_contents(path)
    if (
        not chosen.base
        or not chosen.base_sha
        or git(path, "rev-parse", "HEAD") != chosen.head
        or git(path, "symbolic-ref", "HEAD") != "refs/heads/" + chosen.branch
        or git(chosen.repo, "rev-parse", "--verify", chosen.base) != chosen.base_sha
    ):
        raise GitError("References changed. Review again.")
    git(chosen.repo, "worktree", "remove", "--", str(path))
    print(f"Removed {path}. Branch retained.")


def match_repo(repo_path: str, pattern: str) -> bool:
    """Match a repository path by project directory name, or full path when patterned."""
    if "/" in pattern or os.sep in pattern:
        return fnmatchcase(Path(repo_path).as_posix(), pattern) or fnmatchcase(
            repo_path, pattern
        )
    return fnmatchcase(Path(repo_path).name, pattern)


def matches_filters(
    tree: Tree,
    now: int,
    days: int,
    *,
    merged: bool = False,
    unmerged: bool = False,
    safe: bool = False,
    clean: bool = False,
    stale: bool = False,
    dirty: bool = False,
    locked: bool = False,
    missing: bool = False,
    repos: list[str] | None = None,
    branches: list[str] | None = None,
) -> bool:
    """Return True when a worktree satisfies all active CLI filters."""
    if merged and not tree.merged:
        return False
    if unmerged and tree.merged is not False:
        return False
    if (safe or clean) and not tree.candidate:
        return False
    if stale and (tree.last is None or now - tree.last < days * 86400):
        return False
    if dirty and not (tree.staged or tree.modified or tree.untracked):
        return False
    if locked and "locked" not in tree.blockers:
        return False
    if missing and "missing" not in tree.blockers:
        return False
    if repos and not any(match_repo(tree.repo, pat) for pat in repos):
        return False
    if branches and not any(fnmatchcase(tree.branch, pat) for pat in branches):
        return False
    return True


def matches_prune_filters(
    entry: PruneEntry,
    *,
    repos: list[str] | None = None,
    branches: list[str] | None = None,
) -> bool:
    """Return True when a prune-preview entry satisfies active repo/branch filters."""
    if repos and not any(match_repo(entry.repo, pat) for pat in repos):
        return False
    if branches and (
        entry.branch is None
        or not any(fnmatchcase(entry.branch, pat) for pat in branches)
    ):
        return False
    return True


def sort_prune_entries(
    entries: Sequence[PruneEntry], reverse: bool
) -> list[PruneEntry]:
    ordered = sorted(
        entries,
        key=lambda item: (
            Path(item.repo).name.casefold(),
            item.repo,
            item.entry.casefold(),
            item.entry,
        ),
    )
    return list(reversed(ordered)) if reverse else ordered


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"klados {__version__}")
        raise typer.Exit()


@app.command()
def main(
    paths: list[Path] | None = typer.Argument(
        None,
        help="Repositories or parents of repositories (default: current directory).",
    ),
    base: str | None = typer.Option(
        None, help="Compare with this local or remote-tracking branch."
    ),
    linked: bool = typer.Option(
        False, "--linked", help="Only linked checkouts, skipping the primary tree."
    ),
    merged: bool = typer.Option(
        False, "--merged", help="Only tips reachable from the base."
    ),
    unmerged: bool = typer.Option(
        False, "--unmerged", help="Only tips ahead of the base."
    ),
    dirty: bool = typer.Option(
        False,
        "--dirty",
        help="Only worktrees with staged, modified, or untracked files.",
    ),
    locked: bool = typer.Option(False, "--locked", help="Only locked worktrees."),
    missing: bool = typer.Option(
        False, "--missing", help="Only worktrees whose checkout directory is missing."
    ),
    repo: list[str] | None = typer.Option(
        None, "--repo", help="Filter by repository name or path glob (repeatable)."
    ),
    branch: list[str] | None = typer.Option(
        None, "--branch", help="Filter by branch name glob (repeatable)."
    ),
    safe: bool = typer.Option(False, "--safe", help="Show cleanup candidates only."),
    stale: bool = typer.Option(False, "--stale", help="Filter by last HEAD activity."),
    days: int = typer.Option(30, min=1, help="Quiet threshold in days."),
    depth: int = typer.Option(
        1, min=1, help="Directory levels to search for repositories."
    ),
    details: bool = typer.Option(
        False,
        "--details",
        help="Include paths, dates, bases, commits and local upstreams.",
    ),
    summary: bool = typer.Option(
        False, "--stats", help="Group counts and blockers by project."
    ),
    clean: bool = typer.Option(
        False, "--clean", help="Preview candidate paths without removing anything."
    ),
    prune_preview: bool = typer.Option(
        False,
        "--prune-preview",
        help="Preview stale .git/worktrees/ entries Git would prune without mutating anything.",
    ),
    sort: SortKey | None = typer.Option(
        None,
        "--sort",
        help="Sort worktrees by age, ahead, behind, branch, repo, files, or created.",
    ),
    reverse: bool = typer.Option(False, "--reverse", help="Reverse the sort order."),
    target: Path | None = typer.Option(
        None,
        "--remove",
        help="Remove a single candidate after interactive confirmation.",
    ),
    machine: bool = typer.Option(
        False, "--json", help="Print a machine-readable inventory."
    ),
    paths_only: bool = typer.Option(
        False, "--paths", help="Print one worktree path per line."
    ),
    csv_out: bool = typer.Option(
        False, "--csv", help="Print a formula-safe CSV inventory."
    ),
    markdown: bool = typer.Option(
        False, "--markdown", help="Print a Markdown table inventory."
    ),
    no_color: bool = typer.Option(False, "--no-color", help="Disable ANSI colors."),
    check_squash: bool = typer.Option(
        False,
        "--check-squash",
        help="Check clean unmerged branches for squash-merged or patch-equivalent commits.",
    ),
    size: bool = typer.Option(
        False,
        "--size",
        help="Measure checkout disk usage and reclaimable candidate space.",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Review Git worktrees across trusted local repositories. No fetch or automatic deletion."""
    try:
        if sum([machine, paths_only, csv_out, markdown]) > 1:
            raise GitError("Use only one of --json, --paths, --csv, or --markdown.")
        if target and any(
            [
                machine,
                paths_only,
                csv_out,
                markdown,
                clean,
                prune_preview,
                summary,
                safe,
                stale,
                merged,
                unmerged,
                dirty,
                locked,
                missing,
                repo,
                branch,
                details,
                linked,
                sort is not None,
                reverse,
                check_squash,
                size,
            ]
        ):
            raise GitError("Use --remove separately from display and filter options.")
        if summary and (clean or details):
            raise GitError("Use --stats separately from --clean or --details.")
        if summary and prune_preview:
            raise GitError("Use --stats separately from --prune-preview.")
        if prune_preview and (paths_only or csv_out or markdown):
            raise GitError(
                "Use --prune-preview separately from --paths, --csv, or --markdown."
            )
        roots = [p.resolve() for p in (paths or [Path(".")])]
        if target and len(roots) != 1:
            raise GitError("Use one scan root with --remove.")
        if prune_preview and not clean and not machine:
            prune_entries, errors = prune_preview_many(roots, depth)
            prune_entries = [
                p
                for p in prune_entries
                if matches_prune_filters(p, repos=repo, branches=branch)
            ]
            prune_entries = sort_prune_entries(prune_entries, reverse)
            disable_color = no_color or bool(os.environ.get("NO_COLOR"))
            render_prune_preview(
                Console(
                    color_system=None if disable_color else "auto",
                    no_color=disable_color,
                    highlight=False,
                ),
                prune_entries,
                len({p.repo for p in prune_entries}),
            )
            for error in errors:
                typer.echo(literal(error), err=True)
            if errors:
                raise typer.Exit(1)
            return
        trees, errors = scan_many(
            roots,
            base,
            linked,
            depth,
            check_squash=check_squash,
            measure_size=size,
        )
        now = int(time.time())
        if target:
            if errors:
                raise GitError("Incomplete inventory. Scan a single repository.")
            remove(target, trees, base)
            return
        prune_entries = []
        if prune_preview or (clean and not machine):
            prune_entries, prune_errors = prune_preview_many(roots, depth)
            errors = list(dict.fromkeys([*errors, *prune_errors]))
            prune_entries = [
                p
                for p in prune_entries
                if matches_prune_filters(p, repos=repo, branches=branch)
            ]
            prune_entries = sort_prune_entries(prune_entries, reverse)
        trees = [
            t
            for t in trees
            if matches_filters(
                t,
                now,
                days,
                merged=merged,
                unmerged=unmerged,
                safe=safe,
                clean=clean,
                stale=stale,
                dirty=dirty,
                locked=locked,
                missing=missing,
                repos=repo,
                branches=branch,
            )
        ]
        trees = sort_trees(trees, sort, reverse, now)
        if machine or details or csv_out:
            local_upstreams(trees)
        if machine:
            payload: dict[str, Any] = {
                "stats": stats(trees, now, days, measure_size=size),
                "worktrees": [asdict(t) for t in trees],
                "errors": errors,
            }
            if prune_preview:
                payload["prune_preview"] = [asdict(p) for p in prune_entries]
            typer.echo(json.dumps(payload, indent=2))
        elif paths_only:
            if trees:
                typer.echo(render_paths(trees))
            for error in errors:
                typer.echo(literal(error), err=True)
        elif csv_out:
            typer.echo(render_csv(trees))
            for error in errors:
                typer.echo(literal(error), err=True)
        elif markdown:
            typer.echo(render_markdown(trees, now, details, measure_size=size))
            for error in errors:
                typer.echo(literal(error), err=True)
        else:
            disable_color = no_color or bool(os.environ.get("NO_COLOR"))
            render(
                Console(
                    color_system=None if disable_color else "auto",
                    no_color=disable_color,
                    highlight=False,
                ),
                trees,
                now,
                days,
                details,
                summary,
                clean,
                prune_entries,
                measure_size=size,
            )
            for error in errors:
                typer.echo(literal(error), err=True)
        if errors:
            raise typer.Exit(1)
    except (GitError, OSError, EOFError) as exc:
        typer.echo("klados: " + literal(exc), err=True)
        raise typer.Exit(1) from None


if __name__ == "__main__":
    app()
