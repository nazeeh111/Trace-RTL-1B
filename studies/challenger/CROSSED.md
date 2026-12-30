# Separating construction and selection

This secondary comparison asks whether changing the guide that designs the proposals helps when the final selector stays fixed. It also measures the reverse intervention. It uses the eight lowest training-bank digests in each of the three transfer families from [the main protocol](PROTOCOL.md), the same 24 parents as the RTL sensitivity check. It is a paired subset of the main synthetic comparison. It adds no independent processor sample.

The four policies are the three-seed joint estimator, all-feature linear ridge, the analytical blend, and the matched three-seed shuffled-label joint estimator. All fits and hyperparameters are those used by the main experiment. One different development parent, number 409 in the training bank, was used for a mutation smoke test. We froze the crossed design before collecting the new transfer measurements.

Each guide starts with the same 20 seed programs. They include the three published choices, the conventional reference, eight cofactor programs, two signed-row programs and six basis factorizations. After each panel evaluation the guide chooses eight parents by area, timing risk and expected improvement. Five rounds add 40 complete AIGs. The random stream starts from seed 29611 for each guide. Aliases consume a slot. No external measurement occurs while constructing a population.

Permitted mutations include control polarity, carry form, fixed topology, readout basis, terminal and decoder choice. For a pure logic operation, complementing an entire zero-state response and toggling its command phase preserves all displayed bits. A factored program can assign the output XOR or the final carry-controlled multiplexer independently at each bit. Such a mutation changes a data path even when its carry tree stays fixed.

Crossing four generators with four selectors gives 16 methods. Every method receives three reports on its own population, with the same adaptive rule and common fallback as the main test. Identical submitted graphs may share a physical measurement. Their feedback remains private to each requesting method. All submitted graphs must pass the whole-word BDD and isolated ABC, CEC, area and STA checks.

The first name in a result indicates the guide. The second name indicates the selector. The primary pairing for this diagnostic is joint/joint against each alternative used for both roles. To isolate generation, hold the selector fixed and change the guide. To isolate selection, hold the generated population fixed and change the selector. All differences are paired by parent. Given the subset size and number of comparisons, treat estimates as exploratory.

Run this after training. The replay recomputes all 96 generated panels and their decisions, using only the recorded reports.

```bash
python3 "$S/crossed.py" "$BANK" "$RUN/final" "$RUN/crossed"
python3 "$S/crossed.py" "$BANK" "$RUN/final" "$RUN/crossed" \
    --replay "$RUN/crossed/crossed.json.gz"
```

