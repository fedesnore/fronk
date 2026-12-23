"""Fronk pairing state and handoff from the native connection manager."""
import fcntl
import getpass
import hmac
import ipaddress
import os
from pathlib import Path
import re
import secrets
import socket
import struct
import subprocess
import sys
import tempfile

from placement import receive

BUILD = Path(__file__).resolve().parent
LAN = tuple(map(ipaddress.IPv4Network, ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12",
                                      "192.168.0.0/16", "169.254.0.0/16")))
HELLO = struct.Struct("!32sH")
REQUEST = struct.Struct("!32sHH")


def save(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text + "\n")
    os.replace(f.name, path)


def ask(label):
    if not sys.stdin.isatty():
        raise ValueError(f"{label} required on first start")
    print(label + ": ", file=sys.stderr, end="", flush=True)
    return input().strip()


def setup(stack, args):
    """Keep the secret, persistent node identity and model path outside Qwen state."""
    state = args.state_dir.absolute()
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.is_symlink() or state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise ValueError("use a private Nano state directory (mode 0700)")
    role = state / "nano.role"
    if not role.exists() and any(state.iterdir()):
        raise ValueError("use a separate empty Nano state directory")
    lock = stack.enter_context((state / "nano.lock").open("a+"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("another Nano process is using this state directory") from None
    if not role.exists():
        save(role, args.role)
    if role.read_text().strip() != args.role:
        raise ValueError("this state belongs to another role")
    args.state_dir = state
    code = state / "cluster.secret"
    new = not code.exists()
    head = args.role == "head"
    if head and new:
        save(code, secrets.token_hex(16))
    if not head and (new or args.pair or args.secret_stdin):
        if not args.secret_stdin and not sys.stdin.isatty():
            raise ValueError("paste the pairing code at the terminal or use --secret-stdin")
        value = sys.stdin.readline(64) if args.secret_stdin else getpass.getpass("Fronk pairing code: ")
        match = re.fullmatch(r"fronk-v1:([1-4]):([0-9a-f]{32})", value.strip())
        if not match:
            raise ValueError("invalid Fronk pairing code")
        save(state / "burst", match[1])
        save(code, match[2])
    secret = code.read_text().strip()
    burst = "1" if head else (state / "burst").read_text().strip()
    if not re.fullmatch("[0-9a-f]{32}", secret) or burst not in ("1", "2", "3", "4"):
        raise ValueError("invalid saved pairing")
    if head and args.pairing_code:
        if sys.stdout.isatty():
            raise ValueError("--pairing-code needs a pipe")
        print(f"fronk-v1:{burst}:{secret}")
        return None
    if not 1 <= args.discovery_port <= 65535:
        raise ValueError("invalid discovery port")
    name = args.name or re.sub(r"[^a-zA-Z0-9_.-]", "-", socket.gethostname().split(".")[0])[:63]
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,63}", name):
        raise ValueError("invalid node name")
    network = "bind 0.0.0.0\ninterfaces auto"
    if args.interface:
        addr = ipaddress.IPv4Address(args.interface)
        network = f"bind {addr}\ninterface {addr}"
    save(state / "fronk.conf",
         f"name {name}\n{network}\ncontrol-port 0\ndata-port 0\ndiscovery-port {args.discovery_port}\n"
         f"burst {burst}\npassword-env FRONK_NANO_SECRET\nstate-dir .")
    model = state / "model"
    if not args.mini:
        if not args.model:
            args.model = Path(model.read_text().strip() if model.exists() else ask("Nano GGUF path"))
        args.model = args.model.expanduser().resolve(strict=True)
        if not args.model.is_file():
            raise ValueError("expected a Nano GGUF file")
    if head:
        count = state / "nodes"
        if args.nodes is None:
            args.nodes = int(count.read_text() if count.exists() else ask("Number of nodes"))
        if not 1 <= args.nodes <= (4 if args.mini else 20):
            raise ValueError("use 1–4 nodes for Mini or 1–20 for Nano")
        if (new or args.pair or not count.exists()) and sys.stdin.isatty() and sys.stderr.isatty():
            print(f"Fronk pairing code: fronk-v1:{burst}:{secret}", file=sys.stderr)
            ask("Press Return when all nodes are listening")
        if args.prompt is None:
            args.prompt = ask("Prompt")
    return secret.encode("ascii")


def start(stack, args, env, stop):
    channel, child = socket.socketpair()
    stack.enter_context(channel)
    with child:
        proc = subprocess.Popen([BUILD / "nano-pair", args.role], cwd=args.state_dir, env=env,
                                stdin=child, stdout=subprocess.DEVNULL)
        stack.callback(stop, proc)
    return proc, channel


def accept_link(channel):
    size = struct.calcsize("i")
    data, ancillary, flags, _ = channel.recvmsg(1, socket.CMSG_SPACE(size))
    if not data:
        return None
    if (flags & socket.MSG_CTRUNC or len(ancillary) != 1 or
            ancillary[0][:2] != (socket.SOL_SOCKET, socket.SCM_RIGHTS)):
        raise RuntimeError("invalid Fronk socket handoff")
    control = socket.socket(fileno=struct.unpack("i", ancillary[0][2])[0])
    try:
        control.set_inheritable(False)
        control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        control.settimeout(30)
        label = receive(channel, data[0])
        if not re.fullmatch(rb"[0-9a-f]{16} [a-zA-Z0-9_.-]{1,63}", label):
            raise RuntimeError("invalid Fronk node identity")
        return control, label
    except BaseException:
        control.close()
        raise


def discover(stack, args, env, stop):
    proc, channel = start(stack, args, env, stop)
    links = []
    while True:
        link = accept_link(channel)
        if link is None:
            break
        stack.enter_context(link[0])
        links.append(link)
    if proc.wait():
        raise RuntimeError("Fronk discovery or authentication failed")
    if len(links) != args.nodes:
        raise RuntimeError(f"expected {args.nodes} paired nodes, found {len(links)}")
    links.sort(key=lambda item: item[1])
    print("Nano nodes:", ", ".join(label[17:].decode() for _, label in links), file=sys.stderr)
    return links


def endpoint(stack, address="127.0.0.1"):
    udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
    # Darwin's default send buffer is smaller than a 16-row Nano request.
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        udp.setsockopt(socket.SOL_SOCKET, opt, 256 * 1024)
    udp.bind((address, 0))
    return udp


def lan_pair(client, server):
    a, b = ipaddress.IPv4Address(client), ipaddress.IPv4Address(server)
    if a.is_loopback != b.is_loopback or not all(any(ip in net for net in LAN) for ip in (a, b)):
        raise ValueError("direct UDP requires a private IPv4 link")
    return a, b


def negotiate(stack, link, secret, digest, cap=None):
    """Bind the UDP ports, node ID, model and capacity to this authenticated LINK."""
    control, label = link
    local, peer = lan_pair(control.getsockname()[0], control.getpeername()[0])
    udp = endpoint(stack, str(local))
    port = udp.getsockname()[1]
    nonce = secrets.token_bytes(32)
    head = cap is not None
    if head:
        control.sendall(b"NANO\r\n")
        hello = receive(control, HELLO.size)
        _, remote = HELLO.unpack(hello)
        request = REQUEST.pack(nonce, port, cap)
    else:
        hello = HELLO.pack(nonce, port)
        control.sendall(hello)
        request = receive(control, REQUEST.size)
        _, remote, cap = REQUEST.unpack(request)
    if not remote or not 1 <= cap <= 128:
        raise ValueError("invalid Nano port or capacity")
    transcript = b"fronk-nano-v1\0" + hello + request + bytes.fromhex(digest) + label

    def mac(role):
        return hmac.digest(secret, role + transcript, "sha256")

    if head:
        control.sendall(request + mac(b"head"))
    if not hmac.compare_digest(receive(control, 32), mac(b"node" if head else b"head")):
        raise RuntimeError("Nano peer or model mismatch")
    if not head:
        control.sendall(mac(b"node"))
    udp.connect((str(peer), remote))
    control.setblocking(True)
    return (udp, remote, mac(b"udp")), cap
