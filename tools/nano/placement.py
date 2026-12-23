"""One-time Nano placement. Match the cost model and tie break in src/planner.c."""
from bisect import bisect_right
from itertools import accumulate
import math
import statistics
import struct
import time

# The head only exchanges these messages before transferring the descriptors
# to the engine. A different magic prevents older peers from joining a plan.
PLAN = 0x324E5246
HEADER = struct.Struct("<4I")
SWEEP = 5
PROBES = 5


def cost_curve(samples, link_ns, capacity):
    """Time in ns for each positive share, with selection_cost's five-point fit."""
    if not 1 <= capacity <= 128 or len(samples) != min(capacity, SWEEP):
        raise ValueError("invalid Nano sweep or capacity")
    if not math.isfinite(link_ns) or link_ns < 0 or any(
            not math.isfinite(ns) or ns < 1 for ns in samples):
        raise ValueError("invalid Nano timing")
    costs = list(samples)
    if capacity > SWEEP:
        sx = sum(range(1, SWEEP + 1))
        sxx = sum(x*x for x in range(1, SWEEP + 1))
        sy = sum(samples)
        sxy = sum(x*y for x, y in enumerate(samples, 1))
        slope = (SWEEP*sxy - sx*sy) / (SWEEP*sxx - sx*sx)
        intercept = (sy - slope*sx) / SWEEP
        if slope <= 0:
            slope, intercept = 0, sy / SWEEP
        elif intercept < 0:
            slope, intercept = sxy / sxx, 0
        costs.extend(intercept + slope*x for x in range(SWEEP + 1, capacity + 1))
    return list(accumulate((ns + link_ns for ns in costs), max))


def exact_shares(curves, total):
    """Minimize the largest predicted completion time over integer shares."""
    if not 1 <= total <= 128 or not 1 <= len(curves) <= 21:
        raise ValueError("invalid Nano placement size")
    for curve in curves:
        if len(curve) > total or any(not 1 <= t <= 1e15 for t in curve) or any(
                a > b for a, b in zip(curve, curve[1:])):
            raise ValueError("invalid completion curve")
    limits = sorted({t for curve in curves for t in curve})
    if sum(map(len, curves)) < total:
        raise ValueError("not enough slice capacity")
    # At any deadline the number of slices a node can finish is a prefix
    # of its curve. The first deadline covering all slices is optimal.
    lo, hi = 0, len(limits) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(bisect_right(curve, limits[mid]) for curve in curves) >= total:
            hi = mid
        else:
            lo = mid + 1
    shares = [bisect_right(curve, limits[lo]) for curve in curves]
    for _ in range(sum(shares) - total):
        slow = max((i for i, n in enumerate(shares) if n), key=lambda i: curves[i][shares[i]-1])
        shares[slow] -= 1
    return shares


def receive(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise RuntimeError("node disconnected during placement")
        data.extend(part)
    return bytes(data)


def place(sockets, width, capacities):
    """Measure a decode row on each control stream, then assign contiguous ranges."""
    if width not in (128, 4096) or len(sockets) != len(capacities):
        raise ValueError("inconsistent Nano geometry or node count")
    total = width // 32
    d, k = (768, 10) if width == 4096 else (64, 4)
    request = bytes(32 + 4*(d + 2*k))
    response = bytes(32 + 4*d)
    profiles = []
    for sock, cap in zip(sockets, capacities):
        sock.settimeout(600)
        header = HEADER.unpack(receive(sock, HEADER.size))
        if header != (PLAN, width, cap, PROBES):
            raise RuntimeError("incompatible Nano node or slice capacity")
        sweep = struct.Struct(f"<{min(cap, SWEEP)}Q")
        profiles.append(sweep.unpack(receive(sock, sweep.size)))
    curves = []
    for sock, cap, samples in zip(sockets, capacities, profiles):
        times = []
        for _ in range(PROBES):
            start = time.monotonic_ns()
            sock.sendall(request)
            reply = receive(sock, len(response))
            times.append(time.monotonic_ns() - start)
            if reply != response:
                raise RuntimeError("invalid Nano link probe")
        curves.append(cost_curve(samples, statistics.median(times), cap))
    shares = exact_shares(curves, total)
    ranges = []
    offset = 0
    for sock, n in zip(sockets, shares):
        end = offset + 32*n
        sock.sendall(HEADER.pack(PLAN, offset, end, width))
        sock.settimeout(None)
        ranges.append((offset, end))
        offset = end
    if offset != width:
        raise RuntimeError("incomplete Nano placement")
    return ranges
