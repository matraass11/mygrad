#!/usr/bin/env bash
# Sweeps the benchmark harness and emits markdown ready to paste into the
# README (ticket 010). Builds three configurations (Apple clang float64, Apple
# clang float32, g++-15 float64), runs the thread-scaling, im2col-vs-naive and
# mygrad-side comparison benches, and assembles the tables.
#
# Each `bench` invocation prints one tab-separated row to stdout and a
# disclosure block to stderr; only stdout is parsed here.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

COMMIT="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# ---- host detection --------------------------------------------------------
# Every fact in the disclosure header is detected, never assumed. A hardcoded
# machine description silently republishes one machine's spec over another
# machine's timings, which is worse than no header at all. Anything that cannot
# be detected is left out rather than guessed at.

CPU_NAME=""
PERF_CORES=""
EFF_CORES=""
MEM_GB=""
OS_NAME=""

detect_ncpu() {
    local n=""
    if command -v nproc >/dev/null 2>&1; then
        n="$(nproc 2>/dev/null || true)"
    fi
    if [ -z "$n" ] && command -v sysctl >/dev/null 2>&1; then
        n="$(sysctl -n hw.ncpu 2>/dev/null || true)"
    fi
    if [ -z "$n" ]; then
        n="$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)"
    fi
    printf '%s' "$n"
}

HW_NCPU="$(detect_ncpu)"

case "$(uname -s)" in
    Darwin)
        CPU_NAME="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
        # Apple silicon splits its logical cores across performance levels.
        # Intel Macs expose no perflevel keys, so both of these can come back
        # empty and the heterogeneous-core note below is then simply omitted.
        PERF_CORES="$(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null || true)"
        EFF_CORES="$(sysctl -n hw.perflevel1.logicalcpu 2>/dev/null || true)"
        MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || true)"
        if [ -n "$MEM_BYTES" ]; then
            MEM_GB="$((MEM_BYTES / 1024 / 1024 / 1024))"
        fi
        OS_VERSION="$(sw_vers -productVersion 2>/dev/null || true)"
        if [ -n "$OS_VERSION" ]; then
            OS_NAME="macOS $OS_VERSION"
        fi
        ;;
    Linux)
        CPU_NAME="$(awk -F': +' '/^model name/ {print $2; exit}' /proc/cpuinfo 2>/dev/null || true)"
        MEM_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || true)"
        if [ -n "$MEM_KB" ]; then
            MEM_GB="$((MEM_KB / 1024 / 1024))"
        fi
        if [ -r /etc/os-release ]; then
            OS_NAME="$(. /etc/os-release 2>/dev/null; printf '%s' "${PRETTY_NAME:-}")"
        fi
        ;;
esac

if [ -z "$OS_NAME" ]; then
    OS_NAME="$(uname -sr)"
fi

# 1, 2, 4, 8 and the detected core count — deduped and sorted, since the core
# count is often already one of them. An undetectable core count leaves the
# fixed ladder alone rather than inventing a figure to call "auto".
THREAD_COUNTS=($(printf '%s\n' 1 2 4 8 ${HW_NCPU:-} | sort -n -u))

# cmake chooses the compiler itself; read back which one it settled on rather
# than hardcoding a path, so the label always names the binary that was timed.
cache_compiler() {
    grep -m1 '^CMAKE_CXX_COMPILER:' "$1/CMakeCache.txt" 2>/dev/null | cut -d= -f2- || true
}

compiler_version() {
    if [ -z "$1" ]; then return 0; fi
    "$1" --version 2>/dev/null | head -1 || true
}

# A second toolchain for the comparison table: the first one on PATH whose
# version string differs from the host compiler's, so /usr/bin/c++ and
# /usr/bin/g++ backed by the same gcc do not get published as two rows.
find_alt_compiler() {
    local candidate path version
    for candidate in g++-15 g++-14 g++-13 g++ clang++; do
        path="$(command -v "$candidate" 2>/dev/null || true)"
        if [ -z "$path" ]; then continue; fi
        version="$(compiler_version "$path")"
        if [ -z "$version" ] || [ "$version" = "$HOST_CXX_VERSION" ]; then continue; fi
        printf '%s' "$path"
        return 0
    done
}

# build <name> <build-dir> [extra cmake args...] -> prints the bench binary path
build_bench() {
    local name="$1" build_dir="$2"
    shift 2
    cmake -S "$ROOT" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
        -DMYGRAD_BUILD_BENCHMARKS=ON "$@" >/dev/null
    cmake --build "$build_dir" --target bench --parallel 4 >/dev/null
    echo "$build_dir/benchmarks/bench"
}

# run <bench> <mode> [threads] -> prints one TSV row
run_one() {
    local bench="$1" mode="$2" threads="${3:-}"
    if [ -n "$threads" ]; then
        MYGRAD_NUM_THREADS="$threads" "$bench" "$mode" 2>/dev/null
    else
        "$bench" "$mode" 2>/dev/null
    fi
}

# cell <median> <min> <max> -> "median (min-max)"
cell() {
    printf '%s (%s-%s)' "$1" "$2" "$3"
}

# parse_mlp_row <row> -> sets FWD_MED FWD_MIN FWD_MAX FULL_MED FULL_MIN FULL_MAX
parse_mlp_row() {
    IFS=$'\t' read -r _ _ FWD_MED FWD_MIN FWD_MAX FULL_MED FULL_MIN FULL_MAX <<< "$1"
}

# ---- build ---------------------------------------------------------------

DOUBLE_BENCH="$(build_bench double "$ROOT/build-bench")"
SINGLE_BENCH="$(build_bench single "$ROOT/build-bench-single" -DMYGRAD_SINGLE_PRECISION=ON)"

HOST_CXX="$(cache_compiler "$ROOT/build-bench")"
HOST_CXX_VERSION="$(compiler_version "$HOST_CXX")"
if [ -z "$HOST_CXX_VERSION" ]; then
    HOST_CXX_VERSION="unknown compiler"
fi

# ---- markdown ------------------------------------------------------------

# Assembled clause by clause: an undetected field drops out of the line instead
# of printing a placeholder that reads like a measurement.
HOST_LINE=""
if [ -n "$CPU_NAME" ]; then
    HOST_LINE="$CPU_NAME"
fi
if [ -n "$HW_NCPU" ]; then
    CORE_TEXT="$HW_NCPU logical cores"
    if [ -n "$PERF_CORES" ] && [ -n "$EFF_CORES" ]; then
        CORE_TEXT="$CORE_TEXT ($PERF_CORES performance + $EFF_CORES efficiency)"
    fi
    if [ -n "$HOST_LINE" ]; then HOST_LINE="$HOST_LINE, $CORE_TEXT"; else HOST_LINE="$CORE_TEXT"; fi
fi
if [ -n "$MEM_GB" ]; then
    if [ -n "$HOST_LINE" ]; then HOST_LINE="$HOST_LINE, ${MEM_GB} GB"; else HOST_LINE="${MEM_GB} GB"; fi
fi
if [ -n "$HOST_LINE" ]; then HOST_LINE="$HOST_LINE, $OS_NAME."; else HOST_LINE="$OS_NAME."; fi

# Only claim heterogeneous cores where the machine reports them. The fallback is
# a bare ">" rather than an empty string: a truly blank line would end the
# blockquote and split the disclosure into two.
CORE_NOTE=">"
if [ -n "$PERF_CORES" ] && [ -n "$EFF_CORES" ] && [ "$EFF_CORES" -gt 0 ] 2>/dev/null; then
    CORE_NOTE="> The ${PERF_CORES}P+${EFF_CORES}E split is why scaling past $PERF_CORES threads goes sublinear — it is the
> hardware, not a thread-pool defect.
>"
fi

# Thread pinning is available on Linux and not on macOS; say which applies.
if [ "$(uname -s)" = "Darwin" ]; then
    PINNING_NOTE="no thread pinning (macOS has no \`pthread_setaffinity_np\`)"
else
    PINNING_NOTE="no thread pinning"
fi

cat <<EOF
# mygrad benchmarks

> $HOST_LINE
$CORE_NOTE
> $HOST_CXX_VERSION; \`-O3\` Release; commit \`$COMMIT\`.
> 3 warm-ups discarded, 20 timed, median (ms) with a min-max range;
> $PINNING_NOTE. Batch 64 everywhere.
EOF

# Thread scaling — mlp
printf '\n## Thread scaling — MLP (784-100-100-10)\n\n'
printf '| threads | forward (ms) | full step (ms) |\n'
printf '| --- | --- | --- |\n'
for n in "${THREAD_COUNTS[@]}"; do
    parse_mlp_row "$(run_one "$DOUBLE_BENCH" mlp "$n")"
    printf '| %s | %s | %s |\n' "$n" "$(cell "$FWD_MED" "$FWD_MIN" "$FWD_MAX")" "$(cell "$FULL_MED" "$FULL_MIN" "$FULL_MAX")"
done

# Thread scaling — conv
printf '\n## Thread scaling — conv (cats encoder)\n\n'
printf '| threads | forward (ms) | full step (ms) |\n'
printf '| --- | --- | --- |\n'
for n in "${THREAD_COUNTS[@]}"; do
    parse_mlp_row "$(run_one "$DOUBLE_BENCH" conv "$n")"
    printf '| %s | %s | %s |\n' "$n" "$(cell "$FWD_MED" "$FWD_MIN" "$FWD_MAX")" "$(cell "$FULL_MED" "$FULL_MIN" "$FULL_MAX")"
done

# im2col vs naive
printf '\n## im2col vs naive convolution — Conv2d(3, 32, 3, 2, 1), 64 x 3 x 64 x 64\n\n'
printf '| forward | median (ms) |\n'
printf '| --- | --- |\n'
IFS=$'\t' read -r _ _ IM2COL_MED IM2COL_MIN IM2COL_MAX NAIVE_MED NAIVE_MIN NAIVE_MAX \
    <<< "$(run_one "$DOUBLE_BENCH" im2col)"
printf '| im2col | %s |\n' "$(cell "$IM2COL_MED" "$IM2COL_MIN" "$IM2COL_MAX")"
printf '| naive | %s |\n' "$(cell "$NAIVE_MED" "$NAIVE_MIN" "$NAIVE_MAX")"

# mygrad side of the PyTorch comparison
printf '\n## mygrad vs PyTorch — MNIST MLP, batch 64\n\n'
printf '| impl | dtype | forward (ms) | full step (ms) |\n'
printf '| --- | --- | --- | --- |\n'

parse_mlp_row "$(run_one "$DOUBLE_BENCH" mlp)"
F64_FWD_MED="$FWD_MED"; F64_FWD_MIN="$FWD_MIN"; F64_FWD_MAX="$FWD_MAX"
F64_FULL_MED="$FULL_MED"; F64_FULL_MIN="$FULL_MIN"; F64_FULL_MAX="$FULL_MAX"
printf '| mygrad | float64 | %s | %s |\n' \
    "$(cell "$F64_FWD_MED" "$F64_FWD_MIN" "$F64_FWD_MAX")" \
    "$(cell "$F64_FULL_MED" "$F64_FULL_MIN" "$F64_FULL_MAX")"

parse_mlp_row "$(run_one "$SINGLE_BENCH" mlp)"
printf '| mygrad | float32 | %s | %s |\n' \
    "$(cell "$FWD_MED" "$FWD_MIN" "$FWD_MAX")" \
    "$(cell "$FULL_MED" "$FULL_MIN" "$FULL_MAX")"

# PyTorch rows come from pytorch_baseline.py (ticket 012), a separate Python
# environment — nothing in libmygrad.a or the examples needs Python.
if command -v python3 >/dev/null 2>&1 && python3 -c 'import torch' >/dev/null 2>&1; then
    # Without a detected core count, let the script fall back to its own
    # os.cpu_count() rather than passing a number this side made up.
    if [ -n "$HW_NCPU" ]; then
        python3 "$ROOT/benchmarks/pytorch_baseline.py" --threads "$HW_NCPU"
    else
        python3 "$ROOT/benchmarks/pytorch_baseline.py"
    fi
else
    printf '| PyTorch | float64 | (install torch: `pip install -r benchmarks/requirements.txt`) | — |\n'
    printf '| PyTorch | float32 | (install torch: `pip install -r benchmarks/requirements.txt`) | — |\n'
fi

# ---- compiler comparison ---------------------------------------------------

ALT_CXX="$(find_alt_compiler)"

if [ -n "$ALT_CXX" ]; then
    ALT_BENCH="$(build_bench alt "$ROOT/build-bench-gcc" -DCMAKE_CXX_COMPILER="$ALT_CXX")"
    ALT_VERSION="$(compiler_version "$ALT_CXX")"
    parse_mlp_row "$(run_one "$ALT_BENCH" mlp)"

    # The standard-library half of this claim only holds where the two
    # toolchains actually ship different ones, so it is stated only there.
    STDLIB_NOTE=""
    if [ "$(uname -s)" = "Darwin" ] && [[ "$HOST_CXX_VERSION" == *"Apple clang"* ]]; then
        STDLIB_NOTE="Apple clang links libc++ and a Homebrew g++ links libstdc++, so these two
rows differ in standard library as well as in compiler.
"
    fi

    cat <<EOF

## Compiler — MLP, batch 64, auto threads

${STDLIB_NOTE}The pool's hot path is std::function / std::thread / std::queue, so
this measures a compiler together with the standard library it links.

| compiler | forward (ms) | full step (ms) |
| --- | --- | --- |
| $HOST_CXX_VERSION | $(cell "$F64_FWD_MED" "$F64_FWD_MIN" "$F64_FWD_MAX") | $(cell "$F64_FULL_MED" "$F64_FULL_MIN" "$F64_FULL_MAX") |
| $ALT_VERSION | $(cell "$FWD_MED" "$FWD_MIN" "$FWD_MAX") | $(cell "$FULL_MED" "$FULL_MIN" "$FULL_MAX") |
EOF
else
    cat <<EOF

## Compiler comparison

Skipped: no second C++ toolchain found on PATH (tried g++-15, g++-14, g++-13,
g++, clang++ — all either absent or the same compiler as $HOST_CXX_VERSION).
EOF
fi
