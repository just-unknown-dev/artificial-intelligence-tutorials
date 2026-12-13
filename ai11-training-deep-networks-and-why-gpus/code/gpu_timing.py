# AI11 GPU timing: the same float32 math on the CPU and on a graphics card, timed on our machine (a laptop).
# - G1: what one tiny operation costs on each; G2: what moving data to the card costs
# - G3: one training epoch on the handwritten digits (digits_train.npz, from export_digits.py) for three network sizes
# - G4: a matrix-multiply sweep, 64 x 64 up to 8,192 x 8,192: time per multiply and achieved TFLOPS (2 n^3 operations / time)
# How it times: fixed sizes and seeds; warm-up runs first (at least half a second of them, so clocks and thread pools are
# awake); torch.cuda.synchronize() around every timed GPU block (the GPU runs asynchronously, so without it you'd time only
# the launch); and the median of repeated blocks. float32 everywhere, with TF32 off (torch.set_float32_matmul_precision(
# "highest"), PyTorch's default). The heavy sweep runs last, after a one-minute pause, because a hot laptop slows
# down; it makes three passes and reports each cell's median. Times still vary run to run
# (clock speeds, temperature, power settings, other programs), so the numbers are "timed on our machine", not a benchmark.
# Run:  python gpu_timing.py > gpu_timing.txt      (needs: a CUDA build of PyTorch, an NVIDIA GPU, numpy)

import os
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
from torch import nn

torch.set_float32_matmul_precision("highest")              # true float32 matmuls (no TF32), PyTorch's default
GPU, CPU = torch.device("cuda"), torch.device("cpu")
ALL_THREADS = torch.get_num_threads()                      # PyTorch's default: one thread per physical core


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def gpu_driver():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def timed_block(fn, reps, device):
    """Seconds per call, for `reps` calls in a row (synchronizing with the GPU before and after)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def median_time(fn, device, warmup=3, block=0.05, repeats=7, warm_s=0.5):
    """Warm up (at least `warmup` calls and `warm_s` seconds), pick how many calls make a ~`block`-second timed block,
    then the median of `repeats` blocks."""
    t_end = time.perf_counter() + warm_s
    i = 0
    while i < warmup or time.perf_counter() < t_end:
        fn()
        i += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    one = timed_block(fn, 1, device)
    reps = max(1, int(block / max(one, 1e-7)))
    return statistics.median(timed_block(fn, reps, device) for _ in range(repeats))


# ---------------------------------------------------------------------------------------------------------
print("== G0. the machine ==")
props = torch.cuda.get_device_properties(0)
print(f"GPU: {torch.cuda.get_device_name(0)}, {props.total_memory / 2 ** 30:.1f} GB, {props.multi_processor_count} streaming "
      f"multiprocessors, compute capability {props.major}.{props.minor}; NVIDIA driver {gpu_driver()}")
print(f"CPU: {cpu_name()}; {os.cpu_count()} hardware threads; PyTorch uses {ALL_THREADS} threads by default (one per core)")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, NumPy {np.__version__}, Python {platform.python_version()}, "
      f"{platform.system()} {platform.release()}")
print(f"float32 matmul precision: {torch.get_float32_matmul_precision()} (TF32 for matmuls: {torch.backends.cuda.matmul.allow_tf32})")
print()

# ---------------------------------------------------------------------------------------------------------
print("== G1. the cost of one tiny operation (adding 1 to a single number), and of a 64 x 64 multiply ==")
for label, device in (("CPU", CPU), ("GPU", GPU)):
    x = torch.zeros(1, device=device)
    t_add = median_time(lambda: x.add_(1), device, warmup=100, block=0.1)
    s = torch.randn(64, 64, device=device)
    o = torch.empty(64, 64, device=device)
    t_mm = median_time(lambda: torch.mm(s, s, out=o), device, warmup=100, block=0.1)
    print(f"  {label}: one tiny add {t_add * 1e6:.2f} microseconds; one 64 x 64 multiply {t_mm * 1e6:.2f} microseconds")
x = torch.zeros(1, device=GPU)
t_sync = median_time(lambda: x.add_(1).item(), GPU, warmup=100, block=0.1)
print(f"  GPU, one tiny add and then reading the answer back (.item(), waits for the GPU): {t_sync * 1e6:.2f} microseconds")
print("  (each GPU operation is a separate 'kernel launch' with a fixed start-up cost; tiny work can't hide it)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== G2. moving data ==")
d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "digits_train.npz"))
Xd = torch.tensor(d["X_train"] / 16, dtype=torch.float32)
yd = torch.tensor(d["y_train"], dtype=torch.long)
for label, t_ in (("the 1,077 training digits", Xd), ("a 256 MiB tensor", torch.randn(64 * 2 ** 20))):
    nbytes = t_.numel() * 4
    secs = median_time(lambda: t_.to(GPU), GPU, warmup=3, block=0.05)
    print(f"  CPU memory -> GPU memory (over PCIe, from ordinary memory), {label} ({nbytes:,} bytes): {secs * 1000:.3f} ms "
          f"({nbytes / secs / 1e9:.1f} GB/s)")
for label, device in (("CPU", CPU), ("GPU", GPU)):
    src = torch.randn(64 * 2 ** 20, device=device)
    dst = torch.empty_like(src)
    secs = median_time(lambda: dst.copy_(src), device, warmup=3, block=0.2)
    print(f"  copying 256 MiB within {label} memory: {secs * 1000:.2f} ms ({2 * src.numel() * 4 / secs / 1e9:.0f} GB/s read + write)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== G3. one training epoch on the digits: CPU vs GPU ==")
print(f"data: {len(Xd):,} training images, already in the device's memory; Adam 0.001; the same start (torch.manual_seed(0)) "
      f"and shuffles; time = median of 7 epochs, after half a second of busy work and 2 warm-up epochs")
lossf = nn.CrossEntropyLoss()


def make_net(sizes):
    torch.manual_seed(0)
    mods = []
    for i, (fi, fo) in enumerate(zip(sizes[:-1], sizes[1:])):
        mods.append(nn.Linear(fi, fo))
        if i < len(sizes) - 2:
            mods.append(nn.ReLU())
    return nn.Sequential(*mods)


def spin(device, seconds=0.5):
    """Half a second of busy work on the device first, so its clocks (and the CPU's thread pool) are awake."""
    m = torch.randn(256, 256, device=device)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        torch.mm(m, m)
        if device.type == "cuda":
            torch.cuda.synchronize()


def epoch_time(sizes, bs, device, threads=ALL_THREADS):
    torch.set_num_threads(threads)
    spin(device)
    model = make_net(sizes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    X_, y_ = Xd.to(device), yd.to(device)
    g = torch.Generator().manual_seed(0)
    last = []

    def one_epoch():
        for idx in torch.randperm(len(X_), generator=g).to(device).split(bs):
            opt.zero_grad()
            loss = lossf(model(X_[idx]), y_[idx])
            loss.backward()
            opt.step()
        last[:] = [loss]

    for _ in range(2):
        one_epoch()
    times = [timed_block(one_epoch, 1, device) for _ in range(7)]
    torch.set_num_threads(ALL_THREADS)
    return statistics.median(times), last[0].item()


NETS = (((64, 16, 10), "AI09's digit reader"), ((64, 512, 512, 10), "AI10's larger one"), ((64, 4096, 4096, 10), "a wide one"))
for sizes, name in NETS:
    knobs = sum(p.numel() for p in make_net(sizes).parameters())
    for bs in (32, len(Xd)):
        steps = -(-len(Xd) // bs)
        t_cpu, l_cpu = epoch_time(sizes, bs, CPU)
        t_gpu, l_gpu = epoch_time(sizes, bs, GPU)
        one = ""
        if sizes[1] != 4096:
            t_1, _ = epoch_time(sizes, bs, CPU, threads=1)
            one = f"; CPU, 1 thread {t_1 * 1000:.2f} ms"
        print(f"  {' -> '.join(map(str, sizes))} ({name}, {knobs:,} knobs), batches of {bs:,} ({steps} step{'s' if steps > 1 else ''}): "
              f"CPU, all cores {t_cpu * 1000:.2f} ms; GPU {t_gpu * 1000:.2f} ms{one}; GPU vs all cores {t_cpu / t_gpu:.2f} x "
              f"(last batch's loss after 9 epochs: CPU {l_cpu:.4f}, GPU {l_gpu:.4f})")
print("  (below 1 x, the GPU is slower: each step is a few dozen tiny operations, and each has a fixed start-up cost)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== G4. one matrix multiply, n x n times n x n, float32: CPU vs GPU ==")
PASSES = 3
print(f"time per multiply = the median of {PASSES} full passes over the sizes (each pass's value is itself a median of repeated "
      f"blocks; [the {PASSES} passes] shown in brackets); TFLOPS = 2 n^3 floating-point operations (n^3 multiply-adds) / time / 10^12")
time.sleep(60)                                             # let the laptop cool after G3's long CPU runs
w = torch.randn(4096, 4096, device=GPU)                    # wake the GPU from its idle clocks first (about 2 seconds)
t_end = time.perf_counter() + 2
while time.perf_counter() < t_end:
    torch.mm(w, w)
    torch.cuda.synchronize()
del w
SIZES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
CONFIGS = (("CPU, all cores", CPU, ALL_THREADS), ("CPU, 1 thread", CPU, 1), ("GPU", GPU, None))
passes = {n: {label: [] for label, _, _ in CONFIGS} for n in SIZES}
for p in range(PASSES):
    for n in SIZES:
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
        for label, device, threads in CONFIGS:
            if threads == 1 and n == 8192:
                continue                                   # about 8 s per multiply on one thread: skipped
            if threads:
                torch.set_num_threads(threads)
            A, B = a.to(device), b.to(device)
            C = torch.empty(n, n, device=device)
            big = n >= 4096 and device.type == "cpu"
            passes[n][label].append(median_time(lambda: torch.mm(A, B, out=C), device, warmup=1 if big else 3,
                                                block=0.2 if device.type == "cuda" else 0.05, repeats=5 if big else 7))
            if p == 0 and label == "GPU" and n == 1024:
                check = (C.cpu() - torch.mm(a, b)).abs().max().item() / torch.mm(a, b).abs().max().item()
        torch.set_num_threads(ALL_THREADS)
results = {n: {k: statistics.median(v) for k, v in row.items() if v} for n, row in passes.items()}
for n in SIZES:
    parts = [f"{k} {v * 1000:.4g} ms ({2 * n ** 3 / v / 1e12:.3f} TFLOPS) [{', '.join(f'{x * 1000:.4g}' for x in passes[n][k])}]"
             for k, v in results[n].items()]
    print(f"  {n:>5,} x {n:<5,}: " + "; ".join(parts) + f"; GPU vs all cores: {results[n]['CPU, all cores'] / results[n]['GPU']:.2f} x")
print(f"same answer? GPU vs CPU at n = 1,024: largest difference {check:.1e} of the largest value (float32 rounding)")
for n in (2048, 8192):
    torch.set_num_threads(os.cpu_count())
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
    C = torch.empty(n, n)
    t = median_time(lambda: torch.mm(a, b, out=C), CPU, warmup=1, repeats=3 if n == 8192 else 7)
    print(f"  check, CPU with all {os.cpu_count()} hardware threads at n = {n:,}: {t * 1000:.4g} ms ({2 * n ** 3 / t / 1e12:.3f} TFLOPS)")
torch.set_num_threads(ALL_THREADS)
n = 8192
print(f"the big one, n = {n:,} ({n ** 3:,} multiply-adds): CPU (all cores) {results[n]['CPU, all cores']:.3f} s, "
      f"GPU {results[n]['GPU']:.3f} s, {results[n]['CPU, all cores'] / results[n]['GPU']:.1f} x faster")
print(f"for the sweep chart: sizes {list(SIZES)}")
for label, _, _ in CONFIGS:
    ms = [round(results[n_][label] * 1000, 4) if label in results[n_] else None for n_ in SIZES]
    tf = [round(2 * n_ ** 3 / results[n_][label] / 1e12, 3) if label in results[n_] else None for n_ in SIZES]
    print(f"  {label}: ms {ms}; TFLOPS {tf}")
