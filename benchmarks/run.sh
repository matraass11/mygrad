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
CLANG="/usr/bin/c++"
GPP="/opt/homebrew/bin/g++-15"

COMMIT="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CLANG_VERSION="$("$CLANG" --version 2>/dev/null | head -1)"
HW_NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"

# 1, 2, 4, 8, hw.ncpu — deduped and sorted, because hw.ncpu may already be 8.
THREAD_COUNTS=($(printf '%s\n' 1 2 4 8 "$HW_NCPU" | sort -n -u))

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

# ---- markdown ------------------------------------------------------------

cat <<EOF
# mygrad benchmarks

> Apple M2, 8 logical cores (4 performance + 4 efficiency), 16 GB, macOS 26.2.
> The 4P+4E split is why scaling past 4 threads goes sublinear — it is the
> hardware, not a thread-pool defect.
>
> $CLANG_VERSION; \`-O3\` Release; commit \`$COMMIT\`.
> 3 warm-ups discarded, 20 timed, median (ms) with a min-max range; no thread
> pinning (macOS has no \`pthread_setaffinity_np\`). Batch 64 everywhere.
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

printf '| PyTorch | float64 | (ticket 012) | (ticket 012) |\n'
printf '| PyTorch | float32 | (ticket 012) | (ticket 012) |\n'

# ---- compiler comparison ---------------------------------------------------

if [ -x "$GPP" ]; then
    GCC_BENCH="$(build_bench gcc "$ROOT/build-bench-gcc" -DCMAKE_CXX_COMPILER="$GPP")"
    GCC_VERSION="$("$GPP" --version 2>/dev/null | head -1)"
    parse_mlp_row "$(run_one "$GCC_BENCH" mlp)"

    cat <<EOF

## Compiler — MLP, batch 64, auto threads

Apple clang links libc++, g++ on arm64 macOS links libstdc++; the pool's hot
path is std::function / std::thread / std::queue, so this measures compiler and
standard library together.

| compiler | forward (ms) | full step (ms) |
| --- | --- | --- |
| $CLANG_VERSION | $(cell "$F64_FWD_MED" "$F64_FWD_MIN" "$F64_FWD_MAX") | $(cell "$F64_FULL_MED" "$F64_FULL_MIN" "$F64_FULL_MAX") |
| $GCC_VERSION | $(cell "$FWD_MED" "$FWD_MIN" "$FWD_MAX") | $(cell "$FULL_MED" "$FULL_MIN" "$FULL_MAX") |
EOF
else
    cat <<EOF

## Compiler comparison

Skipped: \`$GPP\` not found. Install g++-15 (Homebrew) to produce this table.
EOF
fi
