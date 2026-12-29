"""Read-only checks shared by commit review and chat closeout.

Read only the seven guide pages and local fragment targets. Do not follow links
to other volumes, external URLs, redirects or parent directories.
"""
from datetime import date
from pathlib import PureWindowsPath
import re
import stat
from urllib.parse import unquote


PAGES = (
    "Analysis and Figures.md",
    "01 Raw data and preprocessing.md",
    "02 Discarding and shared methods.md",
    "03 Figure 1.md",
    "04 Figure 2.md",
    "05 Figures 3 and 4.md",
    "Analysis changes.md",
)
LINK = re.compile(r"!?\[([^\]\n]*)\]\((?:<([^>\n]+)>|([^()\s]+))\)")
STAMP = re.compile(r"^\*\*(Full guide review|Guide review baseline) · ([^*\n]+)\*\*$", re.M)
LINE = re.compile(r"L(\d+)(?:-L?(\d+))?")


def headings(text):
    """Heading fragments used by this guide, including repeated headings."""
    names = set(re.findall(r"""(?:id|name)=["']([^"']+)["']""", text))
    for title in re.findall(r"^ {0,3}#{1,6}\s+(.+)$", text, re.M):
        title = LINK.sub(lambda m: m[1], title.strip().lower())
        title = re.sub("<[^>]+>", "", title)
        base = "".join(c for c in title if c.isalnum() or c in " _-").replace(" ", "-")
        name, number = base, 0
        while name in names:
            number += 1
            name = f"{base}-{number}"
        names.add(name)
    return names


def check_guide(home, inspect, *, milestone=False, today=None):
    """The caller supplies the same physical path guard used for receipts."""
    today = today or date.today()
    issues, skipped, pages, cache, dates = [], [], {}, {}, []
    linked, metadata = set(), {}
    verified = fragments = 0

    def info(path):
        if path not in metadata:
            metadata[path] = inspect(home, path)
        return metadata[path]

    def read(path):
        if path not in cache:
            entry = info(path)
            if not stat.S_ISREG(entry.st_mode) or entry.st_size > 16 * 1024 ** 2:
                raise ValueError("expected a text file under 16 MiB")
            text = path.read_text(encoding="utf-8-sig")
            cache[path] = (text, headings(text), len(text.splitlines()))
        return cache[path]

    for name in PAGES:
        try:
            text, titles, _ = read(home / name)
            if not text.strip() or not titles:
                raise ValueError("empty or missing headings")
            pages[name] = text
            if name == PAGES[0] and "review-queue" not in titles:
                issues.append(f"{name} needs a review queue")
        except (ValueError, OSError) as exc:
            issues.append(f"{name} — {exc}")

    for name, text in pages.items():
        for number, line in enumerate(text.splitlines(), 1):
            where = f"{name} line {number}"
            matches = list(LINK.finditer(line))
            if len(matches) != line.count("]("):
                issues.append(f"{where} — inspect unsupported link syntax")
            for match in matches:
                url = match[2] or match[3]
                target, _, fragment = url.partition("#")
                target, fragment = unquote(target), unquote(fragment)
                # Check strings before any filesystem call, even on non-Windows hosts.
                win = PureWindowsPath(target)
                if win.anchor or re.match(r"^[A-Za-z][\w+.-]*:", target):
                    skipped.append(where)
                    continue
                try:
                    if ".." in win.parts or not (target or fragment):
                        raise ValueError("invalid project link")
                    path = home / (target or name)
                    info(path)
                    if fragment:
                        _, titles, length = read(path)
                        span = LINE.fullmatch(fragment)
                        if span:
                            if not 1 <= int(span[1]) <= int(span[2] or span[1]) <= length:
                                raise ValueError("invalid line range")
                        elif fragment not in titles:
                            raise ValueError("missing section")
                        fragments += 1
                    if name == PAGES[0]:
                        linked.add(path)
                    verified += 1
                except (ValueError, OSError) as exc:
                    issues.append(f"{where} — {url} — {exc}")

    for chapter in PAGES[1:]:
        if home / chapter not in linked:
            issues.append(f"Guide index needs a link to {chapter}")
    for kind, value in STAMP.findall(pages.get(PAGES[-1], "")):
        try:
            day = date.fromisoformat(value)
            if day > today or day.isoformat() != value:
                raise ValueError
            dates.append((day, kind))
        except ValueError:
            issues.append(f"Invalid or future review date {value}")
    latest, kind = max(dates) if dates else (None, None)
    reasons = []
    if not latest or (latest.year, latest.month) != (today.year, today.month):
        reasons.append("monthly review" if latest else "no recorded review date")
    if milestone:
        reasons.append("publication milestone")
    return dict(pages=list(pages), verified_links=verified, verified_fragments=fragments,
                skipped_external=skipped, issues=issues, latest_date=latest.isoformat() if latest else None,
                date_source=kind, full_review_due=reasons,
                manual_check="Compare affected chapters, review queue and change log with the work and evidence.")
