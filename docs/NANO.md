# Mistral 5 Nano with the DwarfStar head

Fronk runs Mistral 5 Nano from a single GGUF file. The head and each node
need a copy of the file and a build from the same checkout.

[Who computes what](#who-computes-what) ·
[Build and start](#build-and-start) ·
[Checks](#checks) ·
[Measured speed](#measured-speed)

## Who computes what

In each routed layer, the model selects 10 of 512 experts per token.
Fronk divides each expert into 128 slices of 32 neurons.

| Computer | What it does |
|---|---|
| Head | Runs the dense part, including attention and routing, and adds the results from the nodes |
| Node | Computes its slices of the selected experts that the head does not have in cache |

The head measures each node and its link, then assigns each slice to one
node using **exact Fronk minimax**. The plan minimizes the slowest node's
predicted completion time without exceeding any node's capacity.

The MacBook Pro M4 Pro head also caches whole experts during prefill and
computes them on its GPU.

## Build and start

Use the same Nano checkout and GGUF on each computer. On a trusted private
IPv4 network, Fronk finds the nodes and selects the link to each one.

```sh
git clone --branch engine/mistral-5-nano --single-branch https://github.com/fedesnore/fronk.git fronk-nano
cd fronk-nano
```

The first start builds [DwarfStar](https://github.com/antirez/ds4/tree/3ac9b79bea2dbd8375c47ddf347fe35535197038).
Install a C11 compiler, `make`, Git, Python 3.9 or later, `curl`, `tar` and
`shasum`. The head uses Metal on Apple Silicon. Each computer asks for
the path to the model once and verifies the file at startup.

| File | SHA-256 |
|---|---|
| `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` | `e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b` |

**On the head**, start Fronk and enter the number of nodes. Keep the
pairing code on screen.

```sh
./fronk-nano head
```

**On each node**, start Fronk, paste the code and leave the node running.

```sh
./fronk-nano node
```

**Back on the head**, press Return when all nodes are listening and enter
a prompt. For the next prompt, run `./fronk-nano head` again. Fronk saves
the pairing. To pair a new node, run `./fronk-nano head --pair --nodes N`
with the new total.

## Checks

Use `./fronk-nano head --compare` to compare token IDs and output with
the same model running without slices. Add `--timings` for prefill,
generation and expert cache counters.

## Measured speed

The head's expert cache was enabled for this run.

| Machine | Role | Link to the head |
|---|---|---|
| MacBook Pro M4 Pro | Head | |
| Intel iMac | Expert slices | Thunderbolt |
| MacBook Pro M1 Pro | Expert slices | Thunderbolt |
| HP Ryzen 7 5825U | Expert slices | 2.5 Gb/s Ethernet |

| Reading the prompt (prefill) | Generating text |
|---:|---:|
| **140 tok/s** | **34.77 tok/s** |
