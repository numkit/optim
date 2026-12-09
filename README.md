# numkit/optim

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

Nonlinear root-finding, derivative-free optimization, and mathematical programming solvers for **[NumKit](https://github.com/numkit/numkit)**, built on `numkit_value`, `numkit_sys`, and `stem::optim`.

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **Solver Options (`include/numkit/optim.hpp`)**: `optimset`, `optimget`, and `optimoptions` for building, merging, and querying general and solver-specific (`SolverName`) optimization option structures.
- **C++ & Runtime Solvers**: `fzero` (Brent-Dekker scalar root finding), `fminbnd` (Brent bounded 1-D minimization), and `fminsearch` (Nelder-Mead simplex search), supporting `FnHandle` C++ callbacks and `PluginContext` runtime handles with optional trailing parameters.
- **Embedded Optimization Suite**: Includes embedded `.m` implementations for `fzero`, `fminsearch`, `fminunc`, `fsolve`, `lsqnonlin`, `quadprog`, `linprog`, and `fmincon`.

---

## Building & Testing

CMake target: `numkit_optim` (alias `numkit::optim`), test binary: `numkit_optim_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
