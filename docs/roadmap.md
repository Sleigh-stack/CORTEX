# Roadmap

Ordered by value per unit of complexity. Nothing here is promised with a date.

## Next

1. **Specialised element-wise kernels.** Split the generic unary path into typed loops
   for `relu`, `neg` and `sigmoid`; the current generic path is the main reason ReLU is
   slower than NumPy.
2. **Blocked matmul.** Cache-blocked inner loops with optional AVX2/FMA intrinsics, then
   re-run the benchmark to see whether the gap to OpenBLAS narrows.
3. **Pooling and batch normalisation.** These are missing primitives for convolutional
   networks; both fit the existing kernel and backward patterns.
4. **Optimiser state in checkpoints.** Extend the `.cortex` container with an optional
   optimiser section so training can resume.

## Later

5. **Fused attention.** Replace the Python head loop with a native kernel that computes
   scaled dot-product attention for all heads at once.
6. **Learning-rate schedules.** Cosine and linear warm-up, implemented as small callables
   used by the optimiser.
7. **Gradient clipping.** Global-norm clipping in the optimiser.
8. **Convolution variants.** Dilated and grouped convolution.
9. **Studio improvements.** Compare two runs side by side, overlay loss curves, and
   export a run report as PDF.
10. **More examples.** A small image autoencoder and a tabular classification demo.

## Explicitly out of scope

- CUDA or any GPU backend.
- Distributed training.
- A model zoo of pretrained weights.
- Competing with PyTorch on speed.

The project is meant to stay small enough that one engineer can read the whole engine in
an afternoon.
