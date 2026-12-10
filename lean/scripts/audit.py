#!/usr/bin/env python3
# Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
"""Check the axiom dependencies of declarations in CLAIM_MAP.tsv."""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PERMITTED = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN = re.compile(
    r"\b(?:sorry|admit|sorryAx|axiom|native_decide|unsafe|extern|implemented_by|csimp|"
    r"debug\.skipKernelTC|Lean\.ofReduceBool|Lean\.trustCompiler)\b|\bdecide\s+\+native\b"
)
FORBIDDEN_CHALLENGE = re.compile(
    r"\b(?:admit|sorryAx|axiom|native_decide|unsafe|extern|implemented_by|csimp|"
    r"debug\.skipKernelTC|Lean\.ofReduceBool|Lean\.trustCompiler)\b|\bdecide\s+\+native\b"
)
IDENT = r"[^\W\d][\w']*"
NAME = re.compile(rf"{IDENT}(?:\.{IDENT})*")
REPORT = re.compile(
    rf"^'({NAME.pattern})' (?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])[ \t]*$",
    re.MULTILINE,
)


def fail_walk(error):
    raise error


def scan_sources():
    """Scan local Lean files, including comments, strings and hidden files."""
    violations = []
    for folder, dirs, files in os.walk(ROOT, onerror=fail_walk):
        dirs[:] = sorted(d for d in dirs if d not in {".git", ".lake"})
        for filename in sorted(files):
            if not filename.endswith(".lean"):
                continue
            path = Path(folder) / filename
            rel = path.relative_to(ROOT)
            source = path.read_text(encoding="utf-8")
            pattern = FORBIDDEN_CHALLENGE if rel == Path("RegistryChallenge.lean") else FORBIDDEN
            for match in pattern.finditer(source):
                line = source.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line}: {match.group()}")
    if violations:
        raise ValueError("Forbidden Lean source constructs:\n" + "\n".join(violations))


def read_claims():
    locations = {}
    mapped = unmapped = 0
    with (ROOT / "CLAIM_MAP.tsv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", strict=True)
        header = next(rows, [])
        if header.count("lean_declaration") != 1:
            raise ValueError("CLAIM_MAP.tsv must have exactly one lean_declaration column")
        column = header.index("lean_declaration")
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CLAIM_MAP.tsv:{rows.line_num}: expected {len(header)} fields")
            cell = row[column].strip()
            if not cell:
                unmapped += 1
                continue
            for item in cell.split(";"):
                name = item.strip()
                if not NAME.fullmatch(name):
                    raise ValueError(f"CLAIM_MAP.tsv:{rows.line_num}: invalid declaration {name!r}")
                locations.setdefault(name, set()).add(rows.line_num)
            mapped += 1
    if not locations:
        raise ValueError("CLAIM_MAP.tsv contains no mapped declarations")
    return locations, mapped, unmapped


def library_modules():
    sources = sorted((ROOT / "Barrier").rglob("*.lean"))
    if not sources or not (ROOT / "Barrier.lean").is_file():
        raise ValueError("Missing Barrier library sources")
    modules = ["Barrier"]
    base = ROOT / "Barrier"
    for path in sorted(base.rglob("*.lean")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        if not NAME.fullmatch(module):
            raise ValueError(f"Invalid module name for {path.relative_to(ROOT)}")
        modules.append(module)
    if (ROOT / "RegistrySolution.lean").is_file():
        modules.append("RegistrySolution")
    return modules


def probe(names):
    modules = library_modules()
    targets = ["+" + module for module in modules]
    subprocess.run(["lake", "--no-cache", "build", *targets], cwd=ROOT, stdout=sys.stderr, check=True)
    query = "".join(f"import {module}\n" for module in modules)
    query += "".join(f"#print axioms {name}\n" for name in names)
    run = subprocess.run(["lake", "env", "lean", "-j1", "--stdin"], cwd=ROOT,
                         input=query, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         encoding="utf-8")
    if run.returncode:
        sys.stderr.write(run.stdout)
        run.check_returncode()
    reports = {}
    for match in REPORT.finditer(run.stdout):
        name, listing = match.groups()
        if name in reports:
            raise ValueError(f"Duplicate axiom report for {name}")
        axioms = {a.strip() for a in listing.split(",")} if listing else set()
        extra = axioms - PERMITTED
        if extra:
            raise ValueError(f"{name} has unapproved dependencies: {', '.join(sorted(extra))}")
        reports[name] = sorted(axioms)
    expected = set(names)
    if reports.keys() != expected:
        raise ValueError(f"Axiom reports differ from CLAIM_MAP.tsv: missing {sorted(expected - reports.keys())}, "
                         f"unexpected {sorted(reports.keys() - expected)}")
    return reports


def markdown(reports, locations, mapped, unmapped):
    lines = ["# Kernel axiom audit", "",
             f"Lean reported dependencies for {len(reports)} distinct declarations in "
             f"{mapped} mapped rows of CLAIM_MAP.tsv. Rows without a declaration: {unmapped}.", "",
             "The permitted kernel axioms are `propext`, `Classical.choice` and `Quot.sound`. "
             "CLAIM_MAP.tsv describes the scope of each statement.", "",
             "| Lean declaration | CLAIM_MAP.tsv lines | Kernel axioms |", "| --- | --- | --- |"]
    for name, axioms in sorted(reports.items()):
        uses = ", ".join(f"`{a}`" for a in axioms) or "None"
        references = ", ".join(str(n) for n in sorted(locations[name]))
        lines.append(f"| `{name}` | {references} | {uses} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scan", action="store_true", help="check sources and claim-map format before building")
    modes.add_argument("--markdown", action="store_true", help="print the verified audit as Markdown")
    args = parser.parse_args()
    locations, mapped, unmapped = read_claims()
    if args.scan:
        scan_sources()
        print("PASS Source scan and claim-map format.")
        return
    report = markdown(probe(sorted(locations)), locations, mapped, unmapped)
    if args.markdown:
        sys.stdout.write(report)
        return
    if (ROOT / "AUDIT.md").read_bytes() != report.encode("utf-8"):
        raise ValueError("AUDIT.md differs from Lean's reports. Inspect python3 scripts/audit.py --markdown")
    print(f"Audited {len(locations)} distinct declarations across {mapped} mapped rows ({unmapped} unmapped).")
    print("PASS Published AUDIT.md matches the permitted axiom reports.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as error:
        sys.exit(f"Audit failed: {error}")
