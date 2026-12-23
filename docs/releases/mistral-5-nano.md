# Mistral 5 Nano on Fronk

This source release runs Mistral 5 Nano with a DwarfStar head and MXFP4
experts. [NANO.md](../NANO.md) explains how to build and start it.

## What changed

Each Nano expert has 128 slices of 32 neurons. As with Qwen, the head
assigns them using [exact Fronk minimax](../NANO.md#who-computes-what).

## Measured speed

On the [test cluster](../NANO.md#measured-speed), the MacBook Pro M4 Pro
head and three nodes processed the prompt at **140 tok/s** (prefill)
and generated text at **34.77 tok/s**.
