# Selective Gradient Masking and Grokking

This project extends the implementation of [Grokking at the Edge of Numerical Stability](https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability) by Prieto et al.

We investigate whether selectively suppressing correct-class gradients is sufficient to reproduce the FP32 generalization plateau.

The original implementation is preserved, with additional experimental code in `sc_experiment/`.

See the [Original README](ReadMe_Original.md) for details about the original project.

## Experimental Setup

We compare three conditions: FP32, FP64, and FP64M.

- Random seeds: 1–5
- Shared FP64 warmup: 2,000 updates
- Total training: 20,000 updates
- Dataset: Modular addition (mod 113)

## Running Experiments

Run from the repository root:

python -m sc_experiment.runner --seed 1 --warmup 2000 --total 20000 --log-every 100
Repeat for seeds 2–5.

## Results

Experimental code and recorded results are located in `sc_experiment/`.
