#!/usr/bin/env python3
"""Exercise the private CLI on Mini. Optionally compare all Nano routed layers."""
import argparse
import contextlib
import itertools
import math
import random
import re
import select
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

from link import MAGIC, NANO_SHA, READY, clean_env, head_profile, measured_ids, stop, verify
from pairing import lan_pair
from placement import cost_curve, exact_shares

HEADER = struct.Struct("<8I")
PROMPT = "Hello world"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def execute(cmd, status=0, **kwargs):
    result = subprocess.run(cmd, capture_output=True, timeout=180, **kwargs)
    require(result.returncode == status,
            f"{cmd[0]} returned {result.returncode}: {result.stderr[-700:]!r}")
    return result


def check_placement():
    # Compare against every feasible partition on small heterogeneous clusters.
    rng = random.Random(173)
    for _ in range(120):
        size = rng.randint(2, 8)
        curves = [sorted(rng.randint(1, 25) for _ in range(rng.randint(1, size)))
                  for _ in range(rng.randint(1, 4))]
        candidates = itertools.product(*(range(len(c) + 1) for c in curves))
        def finish(plan):
            return max(c[n-1] if n else 0 for c, n in zip(curves, plan))
        best = min((finish(p) for p in candidates if sum(p) == size), default=None)
        try:
            plan = exact_shares(curves, size)
        except ValueError:
            require(best is None, "valid placement rejected")
            continue
        require(sum(plan) == size and finish(plan) == best, "non-optimal Nano placement")
    require(cost_curve([10, 20, 30, 40, 50], 7, 128)[-1] == 1287, "cost extrapolation")
    require(cost_curve([2, 1, 3], 5, 3) == [7, 7, 8], "monotone envelope")
    require(exact_shares([[1, 2], [1, 2]], 3) == [1, 2], "tie break")
    curves = [cost_curve([1, 2, 3, 4, 5], ns, 128) for ns in (0, 8, 999)]
    require(exact_shares(curves, 128) == [68, 60, 0], "link cost or idle node")
    curves[0] = curves[0][:32]
    require(exact_shares(curves, 128) == [32, 96, 0], "capacity bound")
    print("Placement: exact optimum, link costs, capacity and tie handling passed.")


def check_options():
    args = argparse.Namespace(advance="both", lookback=True, gaps=[0.1, 0.3, 0.2],
                              model=Path("unused"), role=None, no_expert_cache=False)
    profile = head_profile(args, "metal", "engine")
    require(profile["FRONK_NEXT"] == "both" and profile["FRONK_LOOKBACK"] == "1"
            and profile["FRONK_MTP_DEPTH"] == "15" and profile["FRONK_RELAY"] == "1"
            and profile["FRONK_HOT"] == "1" and profile["FRONK_WARM_MTP"] == "1",
            "wrong Next profile")
    direct = argparse.Namespace(**{**vars(args), "role": "head"})
    require(head_profile(direct, "metal", "engine") == profile, "different paired profile")
    stream = argparse.Namespace(**{**vars(direct), "advance": None, "lookback": False, "gaps": None})
    require(head_profile(stream, "metal", "engine") == {"FRONK_HOT": "1", "FRONK_PP_CACHE": "2"},
            "expected whole experts on the paired head without MTP")
    for backend, variant in [("cpu", "engine"), ("metal", "reference")]:
        require(not head_profile(stream, backend, variant), "unexpected cache profile")
    stream.no_expert_cache = True
    require(not head_profile(stream, "metal", "engine"), "cache switch ignored")
    stream.no_expert_cache, stream.model = False, None
    require(not head_profile(stream, "metal", "engine"), "Mini selected a Nano cache")
    lan_pair("192.168.3.2", "192.168.3.3")
    for a, b in [("127.0.0.1", "10.0.0.2"), ("192.168.3.2", "224.1.1.1"), ("::1", "::1")]:
        try:
            lan_pair(a, b)
        except ValueError:
            continue
        raise RuntimeError("invalid UDP peer accepted")
    for backend, variant, changes in [
            ("cpu", "engine", {}), ("metal", "reference", {}), ("metal", "engine", {"model": None}),
            ("metal", "engine", {"no_expert_cache": True}),
            ("metal", "engine", {"gaps": [0.1, float("nan"), 1]}),
            ("metal", "engine", {"gaps": None}), ("metal", "engine", {"advance": None})]:
        try:
            head_profile(argparse.Namespace(**{**vars(args), **changes}), backend, variant)
        except ValueError:
            continue
        raise RuntimeError("unsupported configuration accepted")
    for record in [b"", b"frtime 1 2 0.1 0.1\nfrids 7\n", b"frtime 1 1 0.1 0.1\nfrids 7\n"]:
        try:
            measured_ids(record, workers=2)
        except RuntimeError:
            continue
        raise RuntimeError("incomplete timing record accepted")
    record = b"frtime 39 1 0.1 0.1\nfrids 7\nfronk-nano: workers=1 completed=28 rows=1092\n"
    success = b"frcache loaded=504 hits=17 lookups=280 bypassed=1\n"
    require(measured_ids(record + success, 1, True) == [b"7"], "cache counters rejected")
    for bad in [b"", success * 2, success.replace(b"hits=17", b"hits=300"),
                success.replace(b"loaded=504", b"loaded=0"), success.replace(b"hits=17", b"hits=8")]:
        try:
            measured_ids(record + bad, 1, True)
        except RuntimeError:
            continue
        raise RuntimeError("invalid cache counters accepted")


def check_cache(build):
    with tempfile.TemporaryDirectory() as tmp:
        test = Path(tmp) / "check-cache"
        execute(["cc", "-std=c99", "-O1", "-Wl,-dead_strip", "-I", build,
                 Path(__file__).with_name("check_cache.c"), "-o", test,
                 "-framework", "Accelerate", "-lm", "-pthread"])
        execute([test])
    print("Cache: prefill selection, route ownership and slot indices passed.")


def check_pairing(build, expected):
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = str(probe.getsockname()[1])
        common = ["--mini", "--interface", "127.0.0.1", "--discovery-port", port]
        head = [build / "fronk-nano", "head", *common, "--state-dir", Path(tmp) / "head"]
        code = execute(head + ["--pairing-code"]).stdout
        require(re.fullmatch(rb"fronk-v1:1:[a-f0-9]{32}\n", code), "invalid pairing code")
        head.extend(["--prompt", PROMPT, "--tokens", "8"])

        def start(name, secret=None):
            cmd = [build / "fronk-nano", "node", *common, "--name", name,
                   "--state-dir", Path(tmp) / name]
            if secret:
                cmd.append("--secret-stdin")
            peer = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, env=clean_env())
            stack.callback(peer.stderr.close)
            stack.callback(stop, peer)
            if secret:
                peer.stdin.write(secret)
            peer.stdin.close()
            require(select.select([peer.stderr], [], [], 20)[0], "node startup timeout")
            line = peer.stderr.readline()
            match = re.search(rb"listening name=.+ control_port=(\d+)", line)
            require(match and code.strip() not in line, "node did not start privately")
            with socket.create_connection(("127.0.0.1", int(match[1])), timeout=3) as sock:
                sock.sendall(b"NANO\r\n")
                require(not sock.recv(1), "unauthenticated handoff")
            return peer

        wrong = code[:-2] + (b"0" if code[-2] != 48 else b"1") + b"\n"
        bad = start("one", wrong)
        rejected = execute(head + ["--nodes", "1"], 1)
        require(not rejected.stdout and b"authentication" in rejected.stderr, "wrong code accepted")
        stop(bad)
        first = start("one", code)
        missing = execute(head + ["--nodes", "2"], 1)
        require(not missing.stdout and b"found 1" in missing.stderr, "incomplete cluster")
        result = execute(head + ["--nodes", "1"])
        require(result.stdout == expected and b"frudp rounds=66 " in result.stderr,
                "paired generation differs from control or missed UDP")
        stop(first)
        start("one")
        start("two", code)
        for extra in (["--nodes", "2"], []):
            result = execute(head + extra + ["--slice-limits", "1,3", "--compare"])
            require(result.stdout == expected and b"slices=1,3 total=4" in result.stderr and
                    b"8 token IDs and output match" in result.stderr and
                    code.strip() not in result.stderr, "paired reconnect or parity failed")
    print("Pairing: rejected wrong codes and missing nodes, rejoined and matched the control.")


def mini(build):
    model = build / "mini.gguf"
    head = [build / "ds4", "--cpu", "--nothink", "--temp", "0", "-p", PROMPT,
            "-m", model, "--ctx", "2048", "-n", "8", "--prefill-chunk", "32"]
    baseline = execute(head, env=clean_env(), cwd=build)
    require(baseline.stdout.strip() and b"generation:" in baseline.stderr, "empty control")
    check_pairing(build, baseline.stdout)
    launcher = [sys.executable, build / "link.py", "--prompt", PROMPT, "--tokens", "8"]
    for count, extra in [(1, []), (2, []), (3, []), (4, []), (3, ["--udp"])]:
        # Constrain the fixture so every requested rank is exercised even
        # when its measured link latency would otherwise leave it idle.
        limits = {1: "4", 2: "1,3", 3: "1,1,2", 4: "1,1,1,1"}[count]
        result = execute(launcher + ["--workers", str(count), "--slice-limits", limits] + extra,
                         env=clean_env())
        require(f"slices={limits} total=4".encode() in result.stderr, "incorrect ranges")
        require(result.stdout == baseline.stdout, "Mini generation differs from unmodified route")
        marker = f"fronk-nano: workers={count} completed=66 rows=66".encode()
        require(marker in result.stderr, f"missing Mini requests: {result.stderr[-300:]!r}")
        if extra:
            require(b"frudp rounds=66 " in result.stderr, "UDP was not exercised")
    execute(launcher + ["--workers", "5"], 1)
    for limits in ["1,1", "3,0", "2", "1,5", "2,3,2"]:
        rejected = execute(launcher + ["--workers", "2", "--slice-limits", limits], 1)
        require(not rejected.stdout, "invalid capacity produced output")
    env = dict(clean_env(), FRONK_NEXT="both", FRONK_NANO_FDS="3", FRONK_DIRECT="1")
    result = execute(launcher + ["--workers", "2", "--compare", "--raw-prompt"], env=env)
    require(b"Nano parity: 8 token IDs and output match" in result.stderr
            and b"frtime " in result.stderr and b"frids " not in result.stderr,
            "session parity, timing or filtering")
    execute(launcher + ["--advance", "both", "--gaps", "0", "1", "1"], 1)
    worker = [build / "nano-worker", model]
    execute(worker + ["1", "1"], 2, input=b"", env=clean_env())
    execute(worker + ["0", "5"], 2, input=b"", env=clean_env())
    head_frame = HEADER.pack(MAGIC, 1, 3, 1, 64, 4, 16, 128)
    row = struct.pack("<4I4f64f", 0, 1, 2, 3, *([0.25] * 4), *([0.1] * 64))
    good = head_frame + row
    execute(worker + ["0", "1"], input=good, env=clean_env())
    with tempfile.TemporaryDirectory() as tmp:
        rejected = execute([build / "fronk-nano", "node", "--model", model, "--secret-stdin",
                            "--state-dir", Path(tmp) / "bad"], 1, input=b"fronk-v1:1:" + b"0"*32 + b"\n")
    require(not rejected.stdout and b"unexpected GGUF digest" in rejected.stderr, "bad model accepted")
    for bad in [good[:-1], b"bad!" + good[4:], good[:4] + struct.pack("<I", 2) + good[8:],
                head_frame + bytes(16) + row[16:], good[:-4] + struct.pack("<f", math.nan)]:
        invalid = execute(worker + ["0", "1"], 1, input=bad, env=clean_env())
        require(len(invalid.stdout) == READY.size, "invalid request produced a partial")
    # Simulate both a missing participant and a reply for the wrong round.
    for payload in [b"", bytes(32 + 64 * 4), head_frame + struct.pack("<64f", math.nan, *([0] * 63))]:
        client, peer = socket.socketpair()
        with client, peer:
            if payload:
                peer.sendall(payload)
            peer.shutdown(socket.SHUT_WR)
            env = clean_env()
            env["FRONK_NANO_FDS"] = str(client.fileno())
            failed = execute(head, 76, pass_fds=(client.fileno(),), cwd=build, env=env)
            require(b"refusing output" in failed.stderr and not failed.stdout and
                    b"completed=" not in failed.stderr, "incomplete sum")
    print("Mini: CPU control matches 1–4 workers and loopback UDP. Failure checks passed.")


def replay(worker, model, layers, d, k, experts, hidden):
    frames, headers = [], []
    for seq, layer in enumerate(layers, 1):
        header = HEADER.pack(MAGIC, seq, layer, 1, d, k, experts, hidden)
        headers.append(header)
        ids = [(37 * i + layer) % experts for i in range(k)]
        frames.append(header + struct.pack(f"<{k}I{k}f{d}f", *ids, *([1 / k] * k),
                                           *(math.sin(i / 17 + layer) for i in range(d))))
    request = b"".join(frames)
    vector = struct.Struct(f"<{d}f")

    def combine(count, payload=request):
        result, offset = [[0.] * d for _ in layers], 0
        for rank in range(count):
            out = execute([worker, model, str(rank), str(count)], input=payload, env=clean_env()).stdout
            magic, start, end, size = READY.unpack_from(out)
            require((magic, start, size) == (MAGIC, offset, hidden) and start < end and end % 32 == 0,
                    "overlapping or missing neuron blocks")
            offset, pos = end, READY.size
            for i, header in enumerate(headers):
                require(out[pos:pos + HEADER.size] == header, "wrong layer or sequence")
                pos += HEADER.size
                result[i] = [x + y for x, y in zip(result[i], vector.unpack_from(out, pos))]
                pos += vector.size
            require(pos == len(out), "trailing reply")
        require(offset == hidden, "incomplete coverage")
        return result

    # Give a different subset of the routes to the head at each layer.
    # Include misses only, partial hits and hits only, with the original gates.
    def masked(on_head):
        data = bytearray(request)
        for i in range(len(layers)):
            gates = i * (HEADER.size + 4 * (2*k + d)) + HEADER.size + 4*k
            for j in range(k):
                if (j < (i + 1) % (k + 1)) != on_head:
                    struct.pack_into("<f", data, gates + 4*j, 0)
        return data

    errors = []
    head, nodes = combine(1, masked(True)), combine(3, masked(False))
    for i, (layer, whole, split) in enumerate(zip(layers, combine(1), combine(3))):
        norm = math.hypot(*whole)
        require(norm > 0 and math.isfinite(norm), "invalid reference")
        error = math.dist(whole, split) / norm
        require(error <= 1e-5, f"layer {layer}: relative L2 error {error}")
        errors.append(error)
        merged = [a + b for a, b in zip(head[i], nodes[i])]
        require(math.dist(whole, merged) / norm <= 1e-5, f"layer {layer}: cached sum mismatch")
        if (i + 1) % (k + 1) == k:
            require(not any(nodes[i]), "cached expert also computed on a node")
    print(f"{len(layers)} routed layers: maximum relative L2 error (1 vs 3 workers) {max(errors):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    require((build / "backend").read_text().strip() == "cpu", "use a CPU build")
    check_placement()
    check_options()
    if sys.platform == "darwin" and (build / "variant").read_text().strip() == "engine":
        check_cache(build)
    mini(build)
    replay(build / "nano-worker", build / "mini.gguf", [3, 4], 64, 4, 16, 128)
    if args.model:
        verify(args.model, NANO_SHA)
        routed = [5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 20, 21,
                  22, 24, 25, 26, 27, 29, 30, 31, 32, 34, 35, 36, 38, 39]
        replay(build / "nano-worker", args.model.resolve(), routed, 768, 10, 512, 4096)
