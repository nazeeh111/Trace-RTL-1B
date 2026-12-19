# CPU challenge reconstruction

Run from an empty scratch directory with Python 3.10+ and Yosys 0.33 (git 2584903a060) on PATH.

```sh
python3 /path/to/kit/rebuild.py
python3 /path/to/kit/rebuild.py --offline
```

The first invocation downloads files individually from public GitHub revisions into `raw/` and verifies SHA-256 before use. The second uses the existing cache. The exact revisions, upstream licenses and file hashes are in `sources.json`. Keep downloaded sources, normalized RTL and derived netlists local. Preserve upstream notices and review the applicable licenses before any redistribution.

| Project | Default-parameter combinational tops | Upstream license |
|---|---|---|
| [Hazard3](https://github.com/Wren6991/Hazard3) | hazard3_alu, hazard3_branchcmp, hazard3_shift_barrel | Apache-2.0 |
| [tinyriscv](https://github.com/liangkangnan/tinyriscv) | id, ex, ctrl | Apache-2.0 |
| [SERV](https://github.com/olofk/serv) | serv_rf_if | ISC |
| [OR1200](https://github.com/openrisc/or1200) | or1200_mem2reg, or1200_reg2mem | LGPL-2.1-or-later, retain header notices |

Count results by project as well as by block. The standalone shifter is a submodule of the ALU and the two are correlated. The execution unit includes a full 32-by-32 multiplier. A timeout leaves the original in place. These test-only blocks cover combinational CPU functions. They cannot establish processor-level correctness, sequential reset behavior or processor clock frequency.

The script flattens each top and resolves internal undefined values to zero before exporting `designs/<top>.v`. It independently elaborates the upstream files without this transformation and proves the exported RTL equivalent by SAT over all binary input assignments, with undef propagation enabled, no ignored golden X values and no input assumptions. Even reset-named input pins remain free. Inspect `proofs/<top>.txt` for each solver result. A failed proof invalidates the build. Yosys writes both symbolized AIGER formats after `synth -noabc`, `aigmap` and `clean`. The script checks that there is no state, verifies primary port symbols and checks all three artifacts against `expected.json`. These reference proofs cover source normalization only. Independently prove and measure any proposed rewrite before accepting it.
