# When a cheaper next gate makes a worse circuit

A wire between two parts of a circuit can carry different information in different modes. The downstream logic has to read the code that the upstream logic chose. We trained two small neural constructors to exploit this freedom. **Learning helped first attempts. A strong search often recovered the same savings, and scaling to larger interfaces exposed a failure.** These are exploratory synthetic tasks. The sparse billion-parameter model is evaluated [separately](../CPU.md).

## What the networks build

The [first constructor](../cubes/correlate.py) predicts which pairs of input histories a wire must distinguish. The [decoder](../cubes/propose_cubes.py) generates partial codes. An unspecified entry permits either bit when the remaining wires and the next stage can satisfy all observable functions. Every input combination still matters. A single decision emits the code for each stage. In search, the constructor supplies up to 16 options per stage to a dynamic program that prices adjacent implementations. This is a much larger budget.

The [second constructor](surround.py) prices connections using both sides of a tree. A fixed subtree can have two different residual functions under one operation and a single residual under another. The implementation chooses the polarity of each response in each mode. Flipping one choice changes two adjacent gates. A network predicts interactions among those changes and the decoder [builds a program](compare.py). For these small trees there is an [exact alternative](exhaust.py) under the local cost model. That objective does not guarantee minimum mapped or routed area.

## Development evidence

The [scan family split](../cubes/buses.py) precedes fitting on 2,097 generated training parents. The [polarity family split](fabricbook.py) supplies 6,144 training parents. Parent and exclusion digests, rejections and construction rules are in the generators and released books. Most inputs have no relationship to a specific ISA. No processor sources are used. The two development panels below were available during research and are not blind tests. Transfer partitions are excluded from the comparisons.

Area numbers are mean signed percentages relative to binary code on the first panel and neutral polarity on the second. Positive values indicate savings. ABC mapping and the fixed static timing screen are charged to each distinct graph once. No placement, routing or chip measurements enter these columns. The scan panel has 190 inputs and one ineligible reference, leaving 189 direct comparisons. All 288 polarity references are eligible.

| Scan program | One construction | 16 options per stage |
|---|---:|---:|
| Components | 19.566% | |
| Semantic | 13.828% | 21.441% |
| Classical portfolio | | 22.689% |
| Untrained network | 15.396% | 21.812% |
| Local observations | 19.651% | 22.030% |
| Full network | 20.590% | 22.231% |
| INT8 | 20.700% | 22.153% |

The FP32 writer won 153 comparisons, lost 26 and tied 10 against binary on its first attempt. The gap to the strongest fixed first attempt is about one percentage point. The classical portfolio reversed the order under search. These are comparisons of method means, with no claim of statistical superiority. The full [program and timing records](../cubes/results/medium45.json.gz) cover 3,040 proposals, 1,941 unique mappings across parents and 551.15 process CPU seconds.

| Polarity program | Width 1 | Width 4 |
|---|---:|---:|
| Classical beam | 2.395% | 5.624% |
| Untrained network | −14.250% | 0.565% |
| Local features | 1.008% | 5.001% |
| Context and pair terms | 3.946% | 6.104% |
| Context and higher-order terms | 3.473% | 6.180% |
| INT8 pair terms | 3.866% | 6.095% |

A myopic pass saved 3.788%. Exact minimization under the symbolic cost model saved 7.044%. The [comparison](results/pay45peek.json.gz) has 6,048 proposals, 2,195 unique mappings and 716.17 process CPU seconds. On [384 wider development problems](results/grow45.json.gz) we measured graph size alone. The pair model at width one **increased** the count of AND nodes by 3.283% relative to neutral. At width four it saved 1.051%, behind the classical beam at 1.836% and the exact local solver at 5.182%. This is evidence of limited transfer to larger interfaces. All methods use common input functions and mapping settings within a panel. Proposal limits, optimization objectives and CPU work are distinct.

The [intervention ledger](results/area45.json.gz) additionally records 1,536 fitting and 288 development parents with isolated and paired changes. The development rows overlap the polarity panel. They must not be counted as independent evidence. [Relay](../relay) contains complementary exact experiments on carrying partial information across spans.

## Reproduction

Use the repository's Python and EDA environment. Run these commands at repository root. The first two audit existing results. The last regenerates parents and examples, fits the models and checks the output against the published ledgers. Use a dedicated output directory. No external data download is required.

```bash
python3 studies/word_models.py
python3 studies/word_receipts.py
bash studies/lanes/reproduce.sh scratch/word
```

The receipt audit prints the partition, method, graph matches with the reference, total nodes, mean graph saving, valid mappings, comparable pairs, wins, losses, signed area saving on those pairs, and savings with losses reverted divided by all inputs. Graph-only runs have no valid mappings. Run the ledger comparison after regeneration to check exact proposals, costs and labels including failures.

The archives contain 33 independent fits and 99 exports across the two tasks. Each directory has the initial weights, final FP32 weights, INT8 weights and a log with seed, settings and per-epoch costs. The logged epochs sum to 5,293.41 CPU seconds. Training was on CPU. This excludes data generation, verification, startup, interrupted runs and model audits. `scale43611future`, `peek45pair` and `peek45whole` identify the main short-run networks in the tables. Additional seeds and ablations are labeled by their own logs. They are not replications of the mapped tables. No optimizer state or executable pickles are needed for inference.
