#!/usr/bin/env bash
# Copyright (c) 2026 Dave Goel. Licensed under the Apache License, Version 2.0. See LICENSE and NOTICE.
#
# Usage: bash scripts/kernel_replay.sh (after building Barrier).
# Runs the complete replay sequentially. Exit 0 requires all module checks,
# complete safe-name coverage, and acceptance of one export by all six checkers.
# Logs, inventories, the export and its analysis stay in .lake/kernel_replay/run.*.
# The time limit applies separately to each timed invocation. RSS is advisory.
# Exit 1 means a check failed or was skipped; 2 is setup/usage and 3 is
# missing, stale or changed input. Build prerequisites and dependencies first.
set -euo pipefail

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
WORK_DIR=
CHECKER_TIME_LIMIT_SECONDS=2400
MEMORY_WARN_KB=8000000
LIB_NAME=Barrier
EXTRA_LIB_DIRS=()
EXPORT_CHECKERS=("leanchecker --from-export" "leanchecker-paranoid --from-export" "lean4lean --import"
                 "nanoda" "con-leche --verified" "con-ron --verified")

declare -A BIN
SUMMARY=()
ANY_FAIL=0
RUN_EXIT=0 RUN_SECONDS=0 RUN_RSS_KB=0

die() { echo "ERROR: $*" >&2; exit 2; }

setup_work_dirs() {
    local work_root="$PROJECT_DIR/.lake/kernel_replay"
    mkdir -p "$work_root"
    WORK_DIR=$(mktemp -d "$work_root/run.XXXXXXXX") || die "cannot create isolated replay directory"
}

# Prefer tools installed alongside the project's Lean binary. Separately
# installed checkers can be supplied on PATH. Use absolute paths in lake env.
resolve_binary() {
    local name path
    for name in "$@"; do
        path="$TOOLCHAIN_BIN/$name"
        if [[ -f $path && -x $path ]]; then printf '%s\n' "$path"; return 0; fi
    done
    for name in "$@"; do
        if path=$(type -P "$name"); then
            [[ $path == /* ]] || path="$PWD/$path"
            printf '%s\n' "$path"
            return 0
        fi
    done
    return 1
}

setup_environment() {
    cd -- "$PROJECT_DIR"
    local prefix tool elan_bin
    elan_bin="${ELAN_HOME:-${HOME:-}/.elan}/bin"
    if [[ -d $elan_bin ]]; then export PATH="$PATH:$elan_bin"; fi
    [[ -f $LIB_NAME.lean && -d $LIB_NAME ]] || die "expected $LIB_NAME.lean and $LIB_NAME/ in $PROJECT_DIR"
    prefix=$(lean --print-prefix) || die "cannot find the project's Lean toolchain"
    TOOLCHAIN_BIN="$prefix/bin"
    export LEAN_SYSROOT="$prefix"
    export LEAN_NUM_THREADS=1
    export RAYON_NUM_THREADS=1
    export LEAN_ABORT_ON_PANIC=1
    for tool in lean lake leanchecker leanchecker-paranoid leanexport lean4lean con-leche con-ron; do
        BIN[$tool]=$(resolve_binary "$tool") || die "missing $tool in the toolchain bin directory or on PATH"
    done
    BIN[nanoda]=$(resolve_binary nanoda_bin nanoda) || die "cannot find nanoda_bin or nanoda"
    BIN[time]=$(resolve_binary gtime time) || die "GNU time is required"
    BIN[timeout]=$(resolve_binary timeout gtimeout) || die "GNU timeout is required"
    command -v python3 > /dev/null || die "python3 is required"
    command -v rg > /dev/null || die "ripgrep is required"
    setup_work_dirs
    for tool in lean lake leanchecker leanchecker-paranoid leanexport lean4lean nanoda con-leche con-ron time timeout; do
        printf '%s\t%s\n' "$tool" "${BIN[$tool]}"
    done > "$WORK_DIR/tools.tsv"
    HELPER_DIR="$WORK_DIR/helpers"
    mkdir -p "$HELPER_DIR"
    write_constant_lister "$HELPER_DIR/ListConstants.lean"
    write_export_analyzer "$HELPER_DIR/analyze_export.py"
}

# Prints the name of every constant declared in the given .olean files, as a name literal that leanexport can read
# back.  Unsafe and partial constants (compiler helpers such as `_unsafe_rec`) go to stderr: no safe declaration can
# use them, and nanoda refuses them.  A name that cannot be written as a literal is an error (exit 1).
write_constant_lister() {
    cat > "$1" <<'EOF'
import Lean
open Lean

/-- `name` as a name literal that leanexport's `Syntax.decodeNameLit` reads back as `name`: digits for a numeric
component, `Name.escapePart` («...» when needed) for a string one.  `Name.toString` never escapes a name with macro
scopes (`deriving DecidableEq` makes `T.match_on_same_ctor._@.M._hyg.95`), and leanexport panics on those. -/
def nameLiteral (name : Name) : Except String String := do
  let parts ← name.componentsRev.reverse.mapM fun
    | .str _ part => match Name.escapePart part with
      | some escaped => pure escaped
      | none => throw s!"cannot write {name} as a name literal (a component contains »)"
    | .num _ index => pure (toString index)
    | .anonymous => throw s!"anonymous component in {name}"
  return ".".intercalate parts

unsafe def main (oleanFiles : List String) : IO UInt32 := do
  for file in oleanFiles do
    let (data, region) ← readModuleData file
    for info in data.constants do
      if info.isUnsafe || info.isPartial then
        IO.eprintln s!"skipped unsafe/partial: {info.name}"
      else
        match nameLiteral info.name with
        | .ok literal => IO.println literal
        | .error message => IO.eprintln message; return 1
    region.free
  return 0
EOF
}

# Reads an export and a file of requested names.  Prints key=value lines: declaration-record counts, the axioms
# the export declares, and how many requested names it does not declare (those are written to MISSING_FILE).
write_export_analyzer() {
    cat > "$1" <<'EOF'
import hashlib, json, sys

DECLARATION_PREFIXES = tuple(('{"%s":' % kind).encode() for kind in ("axiom", "def", "thm", "opaque", "quot", "inductive"))
export_path, names_path, missing_path = sys.argv[1:4]
names = {0: ()}
declared, axioms = set(), []
counts = {"records": 0, "quot_records": 0, "inductive_records": 0, "inductive_members": 0}
digest = hashlib.sha256()
byte_count = 0
for line in open(export_path, "rb"):
    digest.update(line)
    byte_count += len(line)
    if line.startswith(b'{"in":'):
        record = json.loads(line)
        part = record["str"] if "str" in record else record["num"]
        component = part["str"] if "str" in record else int(part["i"])
        prefix = names[part["pre"]]
        names[record["in"]] = prefix + (component,)
    elif line.startswith(DECLARATION_PREFIXES):   # a declaration record has exactly one key, its kind
        (kind, body), = json.loads(line).items()
        counts["records"] += 1
        if kind == "inductive":
            members = body["types"] + body["ctors"] + body["recs"]
            counts["inductive_records"] += 1
            counts["inductive_members"] += len(members)
            declared.update(names[member["name"]] for member in members)
        else:
            declared.add(names[body["name"]])
            counts["quot_records"] += kind == "quot"
            if kind == "axiom":
                axioms.append(".".join(map(str, names[body["name"]])))

# Compare Lean names by components. For example, «a.b» is one string
# component, while a.b has two; «2» is a string and an unquoted 2 is numeric.
def literal_parts(literal):
    parts = []
    pos = 0
    while pos < len(literal):
        if literal[pos] == "«":
            end = literal.index("»", pos + 1)
            parts.append(literal[pos + 1:end])
            pos = end + 1
        else:
            start = pos
            end = literal.find(".", pos)
            pos = len(literal) if end < 0 else end
            part = literal[start:pos]
            numeric = part and all("0" <= ch <= "9" for ch in part)
            parts.append(int(part) if numeric else part)
        if pos < len(literal) and literal[pos] != ".":
            raise ValueError("invalid name literal: " + literal)
        pos += 1
    return tuple(parts)

with open(names_path, encoding="utf-8") as stream:
    requested = [line.rstrip("\n") for line in stream]
missing = [name for name in requested if literal_parts(name) not in declared]
with open(missing_path, "w", encoding="utf-8") as out:
    out.write("".join(name + "\n" for name in missing))
for key, value in counts.items():
    print(f"{key}={value}")
print(f"requested={len(requested)}")
print(f"missing={len(missing)}")
print(f"bytes={byte_count}")
print("sha256=" + digest.hexdigest())
print("axioms=" + ",".join(axioms))
EOF
}

all_modules() {
    {
        printf '%s\n' "$LIB_NAME"
        rg --files --hidden --no-ignore "$LIB_NAME" "${EXTRA_LIB_DIRS[@]}" -g '*.lean' | sed 's|\.lean$||; s|/|.|g'
    } | LC_ALL=C sort
}
olean_of() { echo "$PROJECT_DIR/.lake/build/lib/lean/${1//.//}.olean"; }
source_of() { echo "$PROJECT_DIR/${1//.//}.lean"; }

# The oleans must exist and be newer than their sources, or the replay would not describe the current code.
# Sets MISSING_MODULES and STALE_MODULES.  (Lake itself compares content hashes; an mtime-only touch shows here.)
check_oleans_fresh() {
    local module
    MISSING_MODULES=(); STALE_MODULES=()
    for module in "$@"; do
        if [[ ! -f $(olean_of "$module") ]]; then MISSING_MODULES+=("$module")
        elif [[ $(source_of "$module") -nt $(olean_of "$module") ]]; then STALE_MODULES+=("$module"); fi
    done
    (( ${#MISSING_MODULES[@]} == 0 && ${#STALE_MODULES[@]} == 0 )) && return 0
    (( ${#MISSING_MODULES[@]} )) && echo "PRECONDITION: no olean for: ${MISSING_MODULES[*]}" >&2
    (( ${#STALE_MODULES[@]} )) && echo "PRECONDITION: olean older than source for: ${STALE_MODULES[*]}" >&2
    return 3
}

# Hash both the current source inventory and artifact contents. This catches source-only edits,
# added/removed modules, and same-size artifact rewrites even when timestamps are preserved.
snapshot_inputs() {
    python3 -I - "$PROJECT_DIR" "$LIB_NAME" "${EXTRA_LIB_DIRS[@]}" <<'PY'
import hashlib, pathlib, sys
root, library = pathlib.Path(sys.argv[1]), sys.argv[2]
extra = sys.argv[3:]
sources = [root / (library + ".lean"), *(root / library).rglob("*.lean")]
for d in extra:
    if (root / d).is_dir():
        sources.extend((root / d).rglob("*.lean"))
sources = sorted(sources)
paths = set(sources)
paths.update(root / name for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"))
for source in sources:
    relative = source.relative_to(root).with_suffix(".olean")
    artifact = root / ".lake/build/lib/lean" / relative
    paths.add(artifact)
    paths.update(artifact.parent.glob(artifact.name + ".*"))
digest = hashlib.sha256()
for path in sorted(paths):
    digest.update(str(path.relative_to(root)).encode() + b"\0")
    if not path.is_file():
        digest.update(b"MISSING\0")
        continue
    with path.open("rb") as stream:
        content = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            content.update(chunk)
    digest.update(b"FILE\0" + content.digest())
print(digest.hexdigest())
PY
}

check_lake_fresh() {
    if ! "${BIN[lake]}" --no-build build "$LIB_NAME" > "$WORK_DIR/build_freshness.log" 2>&1; then
        echo "PRECONDITION: Lake cannot confirm the current sources and dependencies are built; see $WORK_DIR/build_freshness.log" >&2
        return 3
    fi
}

record() { SUMMARY+=("$(printf '%-36s %s' "$1" "$2")"); }

# Runs COMMAND with the time limit at nice 19 under GNU time; stdout to OUT, stderr to ERR (may be the same file).
# Sets RUN_EXIT, RUN_SECONDS, RUN_RSS_KB.
timed_run() {
    local out=$1 err=$2; shift 2
    RUN_EXIT=0
    if [[ $out == "$err" ]]; then
        "${BIN[time]}" -o "$err.time" -f '%e %M' \
            "${BIN[timeout]}" "$CHECKER_TIME_LIMIT_SECONDS" nice -n 19 "$@" > "$out" 2>&1 || RUN_EXIT=$?
    else
        "${BIN[time]}" -o "$err.time" -f '%e %M' \
            "${BIN[timeout]}" "$CHECKER_TIME_LIMIT_SECONDS" nice -n 19 "$@" > "$out" 2> "$err" || RUN_EXIT=$?
    fi
    read -r RUN_SECONDS RUN_RSS_KB < <(tail -n 1 "$err.time")
    [[ $RUN_SECONDS =~ ^[0-9.]+$ && $RUN_RSS_KB =~ ^[0-9]+$ ]] || { RUN_SECONDS=0; RUN_RSS_KB=0; }
}

resource_note() {
    local note
    note=$(awk -v seconds="$RUN_SECONDS" -v kb="$RUN_RSS_KB" \
        'BEGIN { printf "%.0f s, peak RSS %.1f GB", seconds, kb / 1e6 }')
    (( RUN_RSS_KB > MEMORY_WARN_KB )) && note+=" (above 8 GB; RSS includes mapped oleans)"
    echo "$note"
}

show_failure_tail() { echo "---- last lines of $1:" >&2; grep -v '^/\|^backtrace' "$1" | tail -n 12 >&2 || true; }

is_parent_module() {   # true if some other module's name starts with "$1."
    local other
    for other in "${ALL_MODULES[@]}"; do [[ $other == "$1".* ]] && return 0; done
    return 1
}

# (a) Replays the given modules' own declarations, one leanchecker process per module.  leanchecker selects
# modules by NAME PREFIX; a parent module that declares no constants (such as the root `Barrier`)
# is skipped once verified empty, while a parent module that declares constants is replayed with its subtree.
leanchecker_replay() {
    local label=$1; shift
    local module log failed=() parents=0 replayed=0 total_seconds=0 peak_kb=0
    mkdir -p "$LOG_DIR/leanchecker" || return 1
    for module in "$@"; do
        log="$LOG_DIR/leanchecker/$module.log"
        if is_parent_module "$module"; then
            if ! "${BIN[lean]}" -j1 --run "$HELPER_DIR/ListConstants.lean" "$(olean_of "$module")" > "$log" 2>&1; then
                echo "  $module: could not inspect parent olean; see $log" >&2
                failed+=("$module"); continue
            elif [[ ! -s $log ]]; then
                parents=$((parents + 1))
                echo "  $module: parent of other modules and declares no constants; nothing to replay"
                continue
            fi
        fi
        timed_run "$log" "$log" "${BIN[lake]}" env "${BIN[leanchecker]}" "$module"
        replayed=$((replayed + 1))
        total_seconds=$(awk -v a="$total_seconds" -v b="$RUN_SECONDS" 'BEGIN { print a + b }')
        (( RUN_RSS_KB > peak_kb )) && peak_kb=$RUN_RSS_KB
        if (( RUN_EXIT == 0 )); then echo "  $module: accepted"
        else echo "  $module: REJECTED (exit $RUN_EXIT)"; failed+=("$module"); show_failure_tail "$log"; fi
    done
    RUN_SECONDS=$total_seconds; RUN_RSS_KB=$peak_kb
    if (( ${#failed[@]} == 0 && replayed > 0 && parents + replayed == $# )); then
        record "$label" "PASS($replayed modules, $parents confirmed declaration-free parents, $# inventoried, $(resource_note))"
        return 0
    fi
    record "$label" "FAIL(${#failed[@]} failures among $# inventoried modules: ${failed[*]}; see $LOG_DIR/leanchecker)"
    ANY_FAIL=1; return 1
}

# Writes the safe constants of MODULES to NAMES_FILE and the skipped unsafe/partial ones to NAMES_FILE.skipped.
list_constants() {
    local names_file=$1; shift
    local module
    local -a oleans=()
    for module in "$@"; do oleans+=("$(olean_of "$module")"); done
    if ! "${BIN[lean]}" -j1 --run "$HELPER_DIR/ListConstants.lean" "${oleans[@]}" \
        > "$names_file" 2> "$names_file.skipped"; then
        record "leanexport" "FAIL(listing constants failed: $(grep -v '^skipped' "$names_file.skipped" | head -n 1))"
        ANY_FAIL=1; return 1
    fi
}

# Exports the names in NAMES_FILE, with everything they depend on, from an environment importing MODULES.
export_constants() {
    local export_file=$1 names_file=$2; shift 2
    local log="$export_file.log"
    local -a names
    mapfile -t names < "$names_file"
    (( ${#names[@]} > 0 )) || { record "leanexport" "FAIL(no constants to export)"; ANY_FAIL=1; return 1; }
    timed_run "$export_file" "$log" "${BIN[lake]}" env "${BIN[leanexport]}" "$@" -- "${names[@]}"
    if (( RUN_EXIT != 0 )) || [[ -s $log ]]; then
        record "leanexport" "FAIL(exit $RUN_EXIT; $log)"; show_failure_tail "$log"; ANY_FAIL=1; return 1
    fi
}

# Loads the analyzer's key=value lines into EXPORT_* variables; fails unless the export declares every name.
analyze_export() {
    local export_file=$1 names_file=$2 key value
    python3 -I "$HELPER_DIR/analyze_export.py" "$export_file" "$names_file" "$export_file.missing" \
        > "$export_file.analysis" || { record "leanexport" "FAIL(cannot analyze $export_file)"; ANY_FAIL=1; return 1; }
    while IFS='=' read -r key value; do printf -v "EXPORT_${key^^}" '%s' "$value"; done < "$export_file.analysis"
    if (( EXPORT_MISSING != 0 || EXPORT_REQUESTED == 0 || EXPORT_RECORDS == 0 )); then
        record "leanexport" "FAIL(declares $EXPORT_RECORDS records and lacks $EXPORT_MISSING of $EXPORT_REQUESTED requested names; $export_file.missing)"
        ANY_FAIL=1; return 1
    fi
    # con-* count declaration records; lean4lean counts the quotient records
    # as one; nanoda counts each inductive type, constructor and recursor.
    EXPECTED_RECORD_COUNT=$EXPORT_RECORDS
    EXPECTED_LEAN4LEAN_COUNT=$(( EXPORT_RECORDS - (EXPORT_QUOT_RECORDS > 0 ? EXPORT_QUOT_RECORDS - 1 : 0) ))
    EXPECTED_NANODA_COUNT=$(( EXPORT_RECORDS - EXPORT_INDUCTIVE_RECORDS + EXPORT_INDUCTIVE_MEMBERS ))
    record "leanexport" "PASS(all $EXPORT_REQUESTED requested safe names covered, missing=$EXPORT_MISSING; $EXPORT_RECORDS declaration records including dependencies, $(resource_note))"
    record "export identity" "$EXPORT_BYTES bytes, SHA-256 $EXPORT_SHA256"
    record "expected declaration counts" "lean4lean=$EXPECTED_LEAN4LEAN_COUNT, nanoda=$EXPECTED_NANODA_COUNT, con-leche=$EXPECTED_RECORD_COUNT, con-ron=$EXPECTED_RECORD_COUNT"
}

write_nanoda_config() {
    local config=$1 export_file=$2
    python3 -I - "$config" "$export_file" "$EXPORT_AXIOMS" <<'EOF'
import json, sys
config_path, export_path, axioms = sys.argv[1:4]
with open(config_path, "w", encoding="utf-8") as out:
    json.dump({"export_file_path": export_path, "use_stdin": False,
               "permitted_axioms": [name for name in axioms.split(",") if name],
               "unpermitted_axiom_hard_error": True, "num_threads": 1,
               "nat_extension": True, "string_extension": True, "print_success_message": True}, out)
EOF
}

# Runs one export checker.  ACCEPT_REGEX must match its output; if COUNT_REGEX is non-empty, the number it
# captures must equal EXPECTED. A timeout or declined verdict is recorded as
# SKIPPED and makes the complete run unsuccessful.
export_checker() {
    local label=$1 accept_regex=$2 count_regex=$3 expected=$4; shift 4
    local log="$LOG_DIR/export_${label//[^A-Za-z0-9]/_}.log" count reason
    timed_run "$log" "$log" "$@"
    if (( RUN_EXIT == 124 )); then
        record "$label" "SKIPPED(stopped at the ${CHECKER_TIME_LIMIT_SECONDS} s limit; needs longer)"; return 2
    fi
    if (( RUN_EXIT == 2 )) && reason=$(grep -Eo '(declined|not implemented yet): [^[(]*' "$log" | head -n 1) \
        && [[ -n $reason ]]; then
        record "$label" "SKIPPED(checker declines the export, ${reason% }, first at: $(grep -Eo '\[at [a-z]+ [^],]*' "$log" | head -n 1 | cut -c5- || true))"
        return 2
    fi
    if (( RUN_EXIT != 0 )) || ! grep -Eq "$accept_regex" "$log"; then
        record "$label" "FAIL(exit $RUN_EXIT, $(resource_note); $log)"; show_failure_tail "$log"; ANY_FAIL=1; return 1
    fi
    if [[ -z $count_regex ]]; then
        record "$label" "PASS(no count printed; export has $EXPORT_RECORDS records, $(resource_note))"; return 0
    fi
    count=$(grep -Eo "$count_regex" "$log" | grep -Eo '[0-9]+' | tail -n 1 || true)
    if [[ $count != "$expected" ]]; then
        record "$label" "FAIL(reports ${count:-no} declarations, expected $expected; $log)"; ANY_FAIL=1; return 1
    fi
    record "$label" "PASS($count declarations, $(resource_note))"
}

# (b) The 6 checkers on one export, in EXPORT_CHECKERS order.  Same commands as `lake check --paranoid`, but
# nanoda and con-* pinned to one thread.  Returns the number of checkers that did not PASS.
run_export_checkers() {
    local export_file=$1 not_passed=0
    export_checker "${EXPORT_CHECKERS[0]}" "Lean default kernel accepts" "" "" \
        "${BIN[leanchecker]}" --from-export "$export_file" || not_passed=$((not_passed + 1))
    export_checker "${EXPORT_CHECKERS[1]}" "Lean default kernel accepts" "" "" \
        "${BIN[leanchecker-paranoid]}" --from-export "$export_file" || not_passed=$((not_passed + 1))
    export_checker "${EXPORT_CHECKERS[2]}" "^checked [0-9]+ declarations" "^checked [0-9]+ declarations" \
        "$EXPECTED_LEAN4LEAN_COUNT" "${BIN[lean4lean]}" --import "$export_file" || not_passed=$((not_passed + 1))
    if write_nanoda_config "$export_file.nanoda.json" "$export_file"; then
        export_checker "${EXPORT_CHECKERS[3]}" "no typechecker errors" "^Checked [0-9]+ declarations with no typechecker errors" \
            "$EXPECTED_NANODA_COUNT" "${BIN[nanoda]}" "$export_file.nanoda.json" || not_passed=$((not_passed + 1))
    else
        record "${EXPORT_CHECKERS[3]}" "FAIL(could not write nanoda configuration)"
        not_passed=$((not_passed + 1))
    fi
    # Verified mode is the default for these two tools in the pinned toolchain.
    export_checker "${EXPORT_CHECKERS[4]}" "^con-leche: accepted [0-9]+ declarations" "^con-leche: accepted [0-9]+ declarations" \
        "$EXPECTED_RECORD_COUNT" "${BIN[con-leche]}" --jobs=1 "$export_file" || not_passed=$((not_passed + 1))
    export_checker "${EXPORT_CHECKERS[5]}" "^con-ron: accepted [0-9]+ declarations" "^con-ron: accepted [0-9]+ declarations" \
        "$EXPECTED_RECORD_COUNT" "${BIN[con-ron]}" --jobs=1 "$export_file" || not_passed=$((not_passed + 1))
    record "export checker coverage" "$((${#EXPORT_CHECKERS[@]} - not_passed))/${#EXPORT_CHECKERS[@]} accepted"
    return "$not_passed"
}

print_summary() {
    echo
    echo "==== kernel_replay summary $(date '+%Y%m%d__%H:%M') — logs in $LOG_DIR ===="
    printf '%s\n' "${SUMMARY[@]}"
}

main_full_run() {
    local before after changed=0
    local names_file="$WORK_DIR/${LIB_NAME}_constants.txt" export_file="$WORK_DIR/${LIB_NAME}_export.ndjson" label
    before=$(snapshot_inputs) || die "cannot snapshot replay inputs"
    all_modules > "$WORK_DIR/modules.txt" || die "cannot inventory Lean sources"
    mapfile -t ALL_MODULES < "$WORK_DIR/modules.txt"
    (( ${#ALL_MODULES[@]} > 1 )) || die "incomplete module inventory for $LIB_NAME"
    LOG_DIR="$WORK_DIR/logs_$(date +%Y%m%d_%H%M)"
    mkdir -p "$LOG_DIR"
    echo "Project $PROJECT_DIR: ${#ALL_MODULES[@]} modules; tool paths in $WORK_DIR/tools.tsv"
    check_lake_fresh || exit 3
    if ! check_oleans_fresh "${ALL_MODULES[@]}"; then
        echo "PRECONDITION: build the library before replaying it." >&2
        exit 3
    fi

    echo "(a) leanchecker olean replay, one process per module:"
    leanchecker_replay "leanchecker (olean replay)" "${ALL_MODULES[@]}" || ANY_FAIL=1
    echo "(b) leanexport of every safe $LIB_NAME constant with its dependencies..."
    if list_constants "$names_file" "${ALL_MODULES[@]}" \
        && export_constants "$export_file" "$names_file" "${ALL_MODULES[@]}" \
        && analyze_export "$export_file" "$names_file"; then
        echo "    $EXPORT_RECORDS declaration records; running the 6 export checkers..."
        run_export_checkers "$export_file" || ANY_FAIL=1
        record "axioms declared in the export" "${EXPORT_AXIOMS//,/, }"
    else
        ANY_FAIL=1
        for label in "${EXPORT_CHECKERS[@]}"; do record "$label" "SKIPPED(export failed)"; done
        record "export checker coverage" "0/${#EXPORT_CHECKERS[@]} accepted"
    fi
    record "not exported (unsafe/partial)" "$(grep -c '^skipped unsafe/partial:' "$names_file.skipped" || true) declarations listed; native replay scope only"

    after=$(snapshot_inputs) || die "cannot recheck replay inputs"
    printf 'before=%s\nafter=%s\n' "$before" "$after" > "$WORK_DIR/input-snapshots.txt"
    [[ $before == "$after" ]] || changed=1
    (( changed )) && record "consistency" "INCONSISTENT(sources, configuration, module inventory, or artifacts changed; rerun after edits and builds stop)"
    print_summary | tee "$WORK_DIR/summary.txt"
    (( ANY_FAIL )) && exit 1
    (( changed )) && exit 3
    exit 0
}

(( $# == 0 )) || die "usage: bash scripts/kernel_replay.sh"
setup_environment
main_full_run

