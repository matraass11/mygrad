#!/usr/bin/env python3
"""PyTorch side of the mygrad-vs-PyTorch comparison (ticket 012).

Mirrors the mygrad MLP benchmark in benchmarks/bench.cpp (runMlp): the mnist
model 784 -> 100 -> ReLU -> 100 -> ReLU -> 10, Adam at lr=0.001 with mygrad's
epsilon (e^-8, not PyTorch's 1e-8), CrossEntropyLoss, batch 64, synthetic
N(0,1) inputs, Kaiming-normal init. Method (ticket 004): 3 warm-ups discarded,
20 timed, median with a min-max range.

Threads are matched to MYGRAD_NUM_THREADS. The mygrad side of the comparison
runs at the automatic size (hardware_concurrency), so the default here is this
machine's core count; pass --threads to reproduce at another count.

stdout: two markdown table rows (float64 then float32) followed by a disclosure
note (torch version, BLAS backend, thread count), ready to paste into the
README. stderr is reserved for the harness, so the whole stream can be
redirected straight into the results file.
"""

import argparse
import math
import os
import re
import time

import torch


def kaiming_normal_init(module):
    # Matches mygrad's LinearLayer default init: N(0, sqrt(2 / inFeatures)).
    if isinstance(module, torch.nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0,
                              std=math.sqrt(2.0 / module.in_features))
        torch.nn.init.zeros_(module.bias)


def build_model(dtype):
    torch.set_default_dtype(dtype)
    model = torch.nn.Sequential(
        torch.nn.Linear(784, 100), torch.nn.ReLU(),
        torch.nn.Linear(100, 100), torch.nn.ReLU(),
        torch.nn.Linear(100, 10),
    )
    model.apply(kaiming_normal_init)
    return model


def time_once(fn):
    for _ in range(3):
        fn()

    samples = []
    for _ in range(20):
        start = time.perf_counter_ns()
        fn()
        end = time.perf_counter_ns()
        samples.append((end - start) / 1e6)

    samples.sort()
    median = (samples[9] + samples[10]) / 2.0
    return median, samples[0], samples[-1]


def blas_backend():
    match = re.search(r"BLAS_INFO=([^,\s]+)", torch.__config__.show())
    return match.group(1) if match else "unknown"


def cell(median, low, high):
    return f"{median:.3f} ({low:.3f}-{high:.3f})"


def bench(dtype, dtype_name):
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)
    x = torch.randn(64, 784)
    y = torch.arange(64) % 10

    model = build_model(dtype)
    loss = torch.nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=0.001, eps=math.exp(-8))

    def forward_only():
        with torch.no_grad():
            model(x)

    def full_step():
        optim.zero_grad()
        output = model(x)
        loss(output, y).backward()
        optim.step()

    forward = time_once(forward_only)
    full = time_once(full_step)
    print(f"| PyTorch | {dtype_name} | {cell(*forward)} | {cell(*full)} |")
    return forward, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Default detected, not fixed: mygrad's automatic size is
    # hardware_concurrency, so a hardcoded 8 would quietly mismatch the other
    # half of the comparison on any machine that is not this one.
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1,
                        help="torch.set_num_threads; match MYGRAD_NUM_THREADS "
                             "(default: this machine's core count)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    bench(torch.float64, "float64")
    bench(torch.float32, "float32")
    print()
    print(f"> PyTorch {torch.__version__}, BLAS backend '{blas_backend()}', "
          f"{args.threads} threads, interop 1")


if __name__ == "__main__":
    main()
