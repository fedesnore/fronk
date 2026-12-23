# Mistral 5 Nano sources

[Build and start](../../docs/NANO.md#build-and-start) ·
[Checks](../../docs/NANO.md#checks) ·
[Measured speed](../../docs/NANO.md#measured-speed)

| Source | Purpose |
|---|---|
| [build.sh](build.sh) and [engine.sh](engine.sh) | Verify and build DwarfStar with the Nano sources |
| [pair.c](pair.c) and [pairing.py](pairing.py) | Discover and authenticate nodes with Fronk, then open the Nano links |
| [link.py](link.py) | Start the head and nodes, configure the expert cache and check slice ranges |
| [datagram.h](datagram.h) | Authenticate requests and replies on direct links |
| [placement.py](placement.py) | Assign expert slices using exact Fronk minimax |
| [Node kernel](worker.c) | Compute MXFP4 neuron slices |
| [Head](engine/fronk_nano.inc) | Dispatch routes, verify partials and sum each layer |
| [Graph and Metal kernels](engine/ds4-nano.patch) | Integrate CPU and GPU execution |
| [Next-layer projections](engine/fr_next.inc) | Overlap projections with expert computation |
| [check.py](check.py) and [check_cache.c](check_cache.c) | Check placement, cache routing, partial sums and generation parity |

The head lists nodes in persistent ID order. Give `--slice-limits` in
that order. Each active node confirms its range before the first layer.

Run `python3 tools/nano/check.py build/nano/cpu` after building the CPU
target. The suite checks pairing, reconnects and generation on Mini.
On the Metal head, `--no-expert-cache` disables the whole-expert cache.
For MTP and next-layer projections use
`--advance both --lookback --gaps FORK EXTEND PRUNE` with three logit gaps
in the range 0–100.
