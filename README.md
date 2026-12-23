# Mistral 5 Nano on Fronk

Fronk runs Mistral 5 Nano across several computers. DwarfStar runs the
dense part on the head. The nodes compute the experts in parallel.

[Build and start](docs/NANO.md#build-and-start) ·
[Release notes](docs/releases/mistral-5-nano.md) ·
[Source](https://github.com/fedesnore/fronk/tree/engine/mistral-5-nano/tools/nano) ·
[License](LICENSE)

Start `./fronk-nano head` on the head and `./fronk-nano node` on each
node. Enter the head’s pairing code once on each node.

## How it works

Fronk divides each expert into 128 slices of 32 neurons. The head measures
each node and its connection, then assigns the slices using
[exact Fronk minimax](docs/NANO.md#who-computes-what). Each node gets the
same range of slices in every expert, so it can work on any expert the
router selects.

## Measured speed

On the [test cluster](docs/NANO.md#measured-speed), Fronk read the prompt
at **140 tok/s** and generated text at **34.77 tok/s**.
