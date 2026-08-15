# mygrad benchmarks

> Apple M2, 8 logical cores (4 performance + 4 efficiency), 16 GB, macOS 26.2.
> The 4P+4E split is why scaling past 4 threads goes sublinear — it is the
> hardware, not a thread-pool defect.
>
> Apple clang Apple clang version 21.0.0 (clang-2100.1.1.101); `-O3` Release; commit `91877e2`.
> 3 warm-ups discarded, 20 timed, median (ms) with a min-max range; no thread
> pinning (macOS has no `pthread_setaffinity_np`). Batch 64 everywhere.

## Thread scaling — MLP (784-100-100-10)

| threads | forward (ms) | full step (ms) |
| --- | --- | --- |
| 1 | 4.476 (4.297-4.750) | 8.233 (8.005-8.975) |
| 2 | 2.251 (2.214-2.902) | 4.633 (4.383-25.871) |
| 4 | 1.184 (1.171-1.574) | 2.582 (2.514-3.317) |
| 8 | 1.114 (0.905-1.281) | 2.754 (2.470-3.663) |

## Thread scaling — conv (cats encoder)

| threads | forward (ms) | full step (ms) |
| --- | --- | --- |
| 1 | 700.075 (669.524-744.220) | 2236.109 (2206.048-2337.896) |
| 2 | 345.652 (342.162-351.362) | 1194.768 (1167.747-1297.394) |
| 4 | 179.905 (178.194-182.429) | 682.673 (667.945-695.068) |
| 8 | 129.262 (125.384-139.374) | 573.347 (552.660-613.697) |

## im2col vs naive convolution — Conv2d(3, 32, 3, 2, 1), 64 x 3 x 64 x 64

| forward | median (ms) |
| --- | --- |
| im2col | 8.310 (7.718-8.963) |
| naive | 18.594 (17.099-22.609) |

## mygrad vs PyTorch — MNIST MLP, batch 64

| impl | dtype | forward (ms) | full step (ms) |
| --- | --- | --- | --- |
| mygrad | float64 | 1.064 (0.936-1.323) | 2.534 (2.343-2.884) |
| mygrad | float32 | 1.405 (1.064-2.165) | 2.263 (2.030-2.690) |
| PyTorch | float64 | 0.110 (0.093-0.132) | 0.856 (0.788-1.033) |
| PyTorch | float32 | 0.049 (0.048-0.052) | 0.538 (0.493-0.717) |

> PyTorch 2.11.0, BLAS backend 'accelerate', 8 threads, interop 1

## Compiler — MLP, batch 64, auto threads

Apple clang links libc++, g++ on arm64 macOS links libstdc++; the pool's hot
path is std::function / std::thread / std::queue, so this measures compiler and
standard library together.

| compiler | forward (ms) | full step (ms) |
| --- | --- | --- |
| Apple clang (Apple clang version 21.0.0 (clang-2100.1.1.101)) | 1.064 (0.936-1.323) | 2.534 (2.343-2.884) |
| g++ (g++-15 (Homebrew GCC 15.1.0) 15.1.0) | 0.510 (0.481-0.783) | 2.394 (1.933-2.778) |
