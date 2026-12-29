# A held-out ALU with a near tie after routing

The V3 response policy and fixed carry construction both saved about 47% against standard synthesis. Their routed areas differed by just 1.862 µm², or 0.387% of the fixed construction. V3 submitted the winning circuit first. This example cannot establish a benefit from feedback or from the number of neural parameters.

| Implementation | Routed cell area (µm²) | Minimum slack (ns) |
| --- | ---: | ---: |
| ABC, also best of eight at mapping | 904.400 | +0.440354 |
| [Fixed carry portfolio](strongword.json) | 480.928 | +0.173170 |
| [V3 response](respond.json) | 479.066 | +0.185454 |

These are OpenROAD estimates. Each record includes two independent runs for each side. The candidate digest binds the [first clean run](first.json) and [independent replay](second.json) to the same implementation as the panel. The clean run repeated mapping and verification. The route records are from the separate registered campaign.

Use the [reconstruction steps](../../ENROLLMENT.md#reconstruct-and-rerun) through enrollment. Run from the repository root with V3 installed and the same environment. The clean checkout for the included mapping records was `bf23946a60dea6650828cee4f18eb2a549f2c33f`. The small driver below was supplied on standard input in that run.

```sh
python3 "$h/enrolled_local.py" core12_1 "$work/data" "$work/first" --nangate45-2ns
python3 "$h/enrolled_local.py" core12_1 "$work/data" "$work/second" --nangate45-2ns --replay "$work/first"
cmp "$work/first/result.v" "$work/second/result.v"
```

Expected mapped areas are 623.770 and 376.390 µm². The result SHA-256 is `9d9833eb4c601d6a3eb4fd1c6b964b813c3cd16dac80dd555bff4bd27024652c`. The clean run and replay used 553.93 and 311.67 CPU seconds respectively. To regenerate the route records use the panel commands in the same instructions with `--only core12_1 --arms respond strongword`. Use new output paths. Input and result RTL remain local.
