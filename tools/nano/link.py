#!/usr/bin/env python3
"""Start a Fronk head or node for Mistral 5 Nano."""
import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import struct
import subprocess
import sys

import pairing
from pairing import endpoint
from placement import place

BUILD = Path(__file__).resolve().parent
NANO_SHA = "e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b"
READY = struct.Struct("<4I")
MAGIC = 0x314E5246


def verify(model, digest):
    if digest == NANO_SHA:
        print("Verifying Nano GGUF…", file=sys.stderr, flush=True)
    h = hashlib.sha256()
    with model.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"{model}: unexpected GGUF digest")


def clean_env():
    # An inherited flag must never change ownership or redirect FDs.
    return {k: v for k, v in os.environ.items() if not k.startswith("FRONK_")}


def ready(sock):
    data = b""
    sock.settimeout(600)
    while len(data) < READY.size:
        part = sock.recv(READY.size - len(data))
        if not part:
            raise RuntimeError("worker closed during startup")
        data += part
    sock.settimeout(None)
    return READY.unpack(data)


def loopback_pair():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        client = socket.create_connection(listener.getsockname())
        server, peer = listener.accept()
        if peer != client.getsockname():
            client.close()
            server.close()
            raise RuntimeError("unexpected loopback peer")
        return client, server


def configure(stack, env, fds, links):
    # The key travels through an inherited pipe, never the command line.
    r, w = os.pipe()
    stack.callback(os.close, r)
    with os.fdopen(w, "wb") as stream:
        for udp, port, key in links:
            stream.write(struct.pack("<II32s", udp.fileno(), port, key))
            fds.append(udp.fileno())
    fds.append(r)
    env.update(FRONK_UDP_CONFIG=str(r), FRONK_EXPRESS="1")


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def head_profile(args, backend, variant):
    """Cache ownership is independent of transport and speculative decoding."""
    metal = variant == "engine" and backend == "metal" and args.model is not None
    cache = dict(FRONK_HOT="1", FRONK_PP_CACHE="2")
    if args.advance is None:
        if args.lookback or args.gaps is not None:
            raise ValueError("--lookback and --gaps require --advance")
        return cache if metal and args.role == "head" and not args.no_expert_cache else {}
    if not metal or args.no_expert_cache:
        raise ValueError("--advance needs the standard Metal build, a Nano GGUF and the expert cache")
    if args.gaps is None or not all(0 <= gap <= 100 for gap in args.gaps):
        raise ValueError("specify --gaps FORK EXTEND PRUNE with each value in [0, 100]")
    fork, extend, prune = map(str, args.gaps)
    return dict(cache, FRONK_DIRECT="1", FRONK_PARALLEL="1", FRONK_RELAY="1",
                FRONK_NEXT=args.advance, FRONK_LOOKBACK=str(int(args.lookback)),
                FRONK_TREE_ROWS="16", FRONK_MTP_DEPTH="15", FRONK_WARM_MTP="1",
                FRONK_DRAFT_POOL="65536", FRONK_TOP1="1", FRONK_GDP6="1",
                FRONK_FORK_GAP=fork, FRONK_EXTEND_GAP=extend, FRONK_PRUNE_GAP=prune)


def measured_ids(stderr, workers=None, cache=False):
    """Require the engine's own session counters and complete token sequence."""
    timings = re.findall(rb"^frtime (\d+) (\d+) ([0-9.]+) ([0-9.]+)$", stderr, re.M)
    sequences = re.findall(rb"^frids((?: [0-9]+)*)$", stderr, re.M)
    if len(timings) != 1 or len(sequences) != 1:
        raise RuntimeError("missing Nano session timing or token IDs")
    ids = sequences[0].split()
    if not ids or int(timings[0][1]) != len(ids) or not float(timings[0][3]) > 0:
        raise RuntimeError("incomplete or empty Nano generation")
    if workers is not None:
        complete = re.findall(rb"^fronk-nano: workers=(\d+) completed=([1-9]\d*) rows=([1-9]\d*)$",
                              stderr, re.M)
        if len(complete) != 1 or int(complete[0][0]) != workers:
            raise RuntimeError("missing Nano worker completion")
    if cache:
        counts = re.findall(rb"^frcache loaded=(\d+) hits=(\d+) lookups=(\d+) bypassed=(\d+)$",
                            stderr, re.M)
        if len(counts) != 1:
            raise RuntimeError("missing Nano expert cache counters")
        loaded, hits, lookups, bypassed = map(int, counts[0])
        if hits > lookups or 10 * bypassed > hits or (not loaded and lookups):
            raise RuntimeError("inconsistent Nano expert cache counters")
    return ids


def fingerprint(model):
    st = model.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def node(args, secret, model, digest, stamp):
    with contextlib.ExitStack() as stack:
        proc, channel = pairing.start(stack, args, clean_env(), stop)
        while True:
            link = pairing.accept_link(channel)
            if link is None:
                raise RuntimeError(f"Fronk node stopped with status {proc.wait()}")
            with contextlib.ExitStack() as session:
                control = session.enter_context(link[0])
                if fingerprint(model) != stamp:
                    raise RuntimeError("model changed, restart the node to verify it")
                try:
                    udp, cap = pairing.negotiate(session, link, secret, digest)
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"Nano link rejected: {error}", file=sys.stderr)
                    continue
                env, fds = clean_env(), []
                configure(session, env, fds, [udp])
                peer = subprocess.Popen([BUILD / "nano-worker", model, "--plan", str(cap)],
                                        stdin=control, stdout=control, env=env, pass_fds=fds)
                session.callback(stop, peer)
                if peer.wait():
                    print("Nano session failed", file=sys.stderr)


def run(args, secret=None):
    backend = (BUILD / "backend").read_text().strip()
    variant = (BUILD / "variant").read_text().strip()
    model = args.model.resolve() if args.model else BUILD / "mini.gguf"
    digest = NANO_SHA if args.model else (BUILD / "mini.sha256").read_text().split()[0]
    stamp = fingerprint(model)
    verify(model, digest)
    if fingerprint(model) != stamp:
        raise RuntimeError("model changed during verification")
    if args.role and args.model:
        pairing.save(args.state_dir / "model", str(model))
    if args.role == "node":
        return node(args, secret, model, digest, stamp)
    profile = head_profile(args, backend, variant)
    paired = args.role == "head"
    count = args.nodes if paired else args.workers
    width = 4096 if args.model else 128
    if not 1 <= count <= min(21, width // 32):
        raise ValueError("use 1–4 nodes for Mini or 1–21 for Nano")
    total = width // 32
    caps = ([int(x) for x in args.slice_limits.split(",")]
            if args.slice_limits is not None else [total] * count)
    if len(caps) != count or any(not 1 <= cap <= total for cap in caps):
        raise ValueError(f"specify one limit between 1 and {total} slices per node")
    if sum(caps) < total:
        raise ValueError(f"insufficient capacity for {total} slices")
    use_udp = paired or args.udp or args.advance is not None
    if backend not in ("cpu", "metal"):
        raise ValueError("unsupported Nano backend")
    if not 1 <= args.tokens <= 1024:
        raise ValueError("expected 1–1024 output tokens")
    head = [str(BUILD / "ds4"), "--" + backend, "-m", str(model), "--temp", "0",
            "--ctx", "2048", "--prefill-chunk", "64" if profile else "32", "--nothink",
            "-p", args.prompt, "-n", str(args.tokens)]
    if args.raw_prompt:
        head.append("--raw-prompt")
    if args.model and backend == "metal":
        # The whole-expert cache uses only the slots above the 512 MTP slots.
        head.extend(["--ssd-streaming", "--ssd-streaming-cache-experts", "1024" if profile else "512"])
    measure = args.timings or args.compare
    head_env = clean_env()
    if measure or profile:
        head_env["DS4_CLI_FORCE_SESSION"] = "1"
    if measure:
        head_env["FRONK_LOG_IDS"] = "1"
    # Finish the unsliced, greedy control before starting any worker. Both
    # invocations use the same verified file, prompt, context and token limit.
    if args.compare:
        control = subprocess.run(head, env=head_env, cwd=BUILD, capture_output=True)
        if control.returncode:
            raise RuntimeError(f"unsliced control failed with status {control.returncode}")
        expected = measured_ids(control.stderr)
    if args.advance is not None:
        head.extend(["--mtp", "--mtp-draft", "16", "--mtp-timing"])
    with contextlib.ExitStack() as stack:
        sockets, procs, udp_links = [], [], []
        if paired:
            links = pairing.discover(stack, args, clean_env(), stop)
            for link, cap in zip(links, caps):
                udp, _ = pairing.negotiate(stack, link, secret, digest, cap)
                sockets.append(link[0])
                udp_links.append(udp)
        else:
            for cap in caps:
                env, fds = clean_env(), []
                host, child = loopback_pair() if use_udp else socket.socketpair()
                sockets.append(stack.enter_context(host))
                with child:
                    if use_udp:
                        a, b, key = endpoint(stack), endpoint(stack), secrets.token_bytes(32)
                        udp_links.append((a, b.getsockname()[1], key))
                        configure(stack, env, fds, [(b, a.getsockname()[1], key)])
                    proc = subprocess.Popen([BUILD / "nano-worker", model, "--plan", str(cap)],
                                            stdin=child, stdout=child, env=env, pass_fds=fds)
                    procs.append(proc)
                    stack.callback(stop, proc)
        ranges = place(sockets, width, caps)
        active = []
        last = 0
        for i, (sock, (begin, end)) in enumerate(zip(sockets, ranges)):
            if begin == end:
                sock.close()
                continue
            active.append(i)
            if ready(sock) != (MAGIC, begin, end, width) or begin != last or not begin < end <= width:
                raise RuntimeError("node returned a different slice assignment")
            last = end
        if last != width:
            raise RuntimeError("incomplete coverage")
        if paired:
            pairing.save(args.state_dir / "nodes", str(count))
        sockets = [sockets[i] for i in active]
        if udp_links:
            udp_links = [udp_links[i] for i in active]
        shares = ",".join(str((end - begin) // 32) for begin, end in ranges)
        print(f"Nano placement: slices={shares} total={total}", file=sys.stderr)
        env = head_env.copy()
        env.update(profile)
        fds = [s.fileno() for s in sockets]
        env["FRONK_NANO_FDS"] = ",".join(map(str, fds))
        if udp_links:
            configure(stack, env, fds, udp_links)
        # Publish only a completed generation.
        result = subprocess.run(head, env=env, pass_fds=fds, cwd=BUILD,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE if measure else None)
        if result.returncode:
            if measure:
                # Never report a failed exchange as a valid measurement.
                for line in result.stderr.splitlines():
                    if not line.startswith((b"frids", b"frtime", b"ds4: prefill:")):
                        print(line.decode(errors="replace"), file=sys.stderr)
            raise RuntimeError(f"Nano head failed with status {result.returncode}")
        for sock in sockets:
            sock.close()
        for proc in procs:
            if proc.wait(timeout=15):
                raise RuntimeError("worker failed")
        if measure:
            actual = measured_ids(result.stderr, len(active), cache="FRONK_HOT" in profile)
            if args.compare:
                if expected != actual or control.stdout != result.stdout:
                    raise RuntimeError("Nano token IDs or output differ from the unsliced control")
                print(f"Nano parity: {len(actual)} token IDs and output match", file=sys.stderr)
            for line in result.stderr.splitlines():
                if not line.startswith(b"frids"):
                    sys.stderr.buffer.write(line + b"\n")
        sys.stdout.buffer.write(result.stdout)


def options():
    role = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("head", "node") else None
    parser = argparse.ArgumentParser(prog="fronk-nano" + (f" {role}" if role else ""),
                                     description=__doc__, allow_abbrev=False)
    parser.set_defaults(role=role)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", type=Path, help="path to the Nano GGUF")
    if role:
        model.add_argument("--mini", action="store_true", help="use the synthetic test model")
        parser.add_argument("--state-dir", type=Path, default=BUILD.parent / "nano-state" / role)
        parser.add_argument("--pair", action="store_true", help="show or replace the Fronk pairing code")
        parser.add_argument("--interface", help="bind to one IPv4 address (default: automatic)")
        parser.add_argument("--discovery-port", type=int, default=7792)
        parser.add_argument("--name", help="Fronk name (default: hostname)")
        if role == "node":
            parser.add_argument("--secret-stdin", action="store_true", help="read pairing code from stdin")
        else:
            parser.add_argument("--pairing-code", action="store_true", help="write the pairing code to a pipe")
            parser.add_argument("--nodes", type=int, help="expected number of paired nodes")
    else:
        parser.add_argument("--local", "--workers", dest="workers", type=int, default=2)
        parser.add_argument("--udp", action="store_true")
    if role != "node":
        parser.add_argument("--slice-limits", help="comma-separated capacities in node ID order")
        parser.add_argument("--no-expert-cache", action="store_true",
                            help="disable whole-expert caching on the Metal head")
        parser.add_argument("--advance", choices=["off", "route", "gdp", "both", "auto"],
                            help="enable Metal MTP and next-layer projections")
        parser.add_argument("--lookback", action="store_true", help="propose continuations from context")
        parser.add_argument("--gaps", nargs=3, type=float, metavar=("FORK", "EXTEND", "PRUNE"),
                            help="confidence thresholds for Metal token proposals")
        parser.add_argument("--prompt", default=None if role else "Hello world")
        parser.add_argument("--raw-prompt", action="store_true", help="omit the chat template")
        parser.add_argument("--timings", action="store_true", help="report the session's frtime counters")
        parser.add_argument("--compare", action="store_true",
                            help="compare IDs and output with an unsliced greedy session and report timings")
        parser.add_argument("--tokens", type=int, default=8)
    return parser.parse_args(sys.argv[2:] if role else sys.argv[1:])


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        args = options()
        with contextlib.ExitStack() as stack:
            secret = pairing.setup(stack, args) if args.role else None
            if secret or not args.role:
                run(args, secret)
    except KeyboardInterrupt:
        sys.exit(130)
    except (EOFError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"fronk-nano: {error}")
