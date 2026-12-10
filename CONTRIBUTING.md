# Contributing to CORTEX

Thanks for reading the engine closely enough to want to change it.

## Before you start

- Open an issue for anything larger than a bug fix, so the design can be discussed first.
- Keep the project small. CORTEX values readability over feature count; a new abstraction
  must remove more complexity than it adds.
- No new runtime dependencies in the core or the Python package.

## Development setup

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install pybind11 cmake ninja numpy pytest
pip install -r studio/backend/requirements.txt

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build
export PYTHONPATH="$PWD/python"
```

On Windows without a system toolchain, MinGW-w64 works: pass
`-DCMAKE_CXX_COMPILER=g++` and put its `bin` directory on `PATH`.

## Checks that must pass

```bash
python -m pytest tests -q
(cd build && ctest --output-on-failure)
(cd studio/frontend && npm install && npm run build && npm test)
python benchmarks/benchmark.py       # optional, but include numbers if you claim speed
```

Do not weaken a test to make it pass. If a gradient check fails, the backward rule is
usually wrong; fix the rule.

## Style

- C++20, four-space indentation, 100-column soft limit, comments explain *why*.
- Kernels dispatch on dtype through `for_each_dtype`; keep new code on that path.
- Any new differentiable operation needs: forward kernel, backward rule, a
  gradient check in `tests/test_autograd.py`, and one native test if it is numeric.
- Python: type hints on public functions, plain dataclasses over inheritance where
  possible, no hidden global state beyond the framework RNG.

## Commit messages

Short imperative subject, then a paragraph explaining the reason. Reference the issue
when one exists.

## Reporting bugs

Include the platform, compiler, Python version, the exact command, and the full traceback.
For numerical bugs, a minimal reproducing snippet with expected and actual values is worth
more than a screenshot.
