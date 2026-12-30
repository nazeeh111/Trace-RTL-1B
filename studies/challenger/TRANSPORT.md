# Carry state as a readout signal

The primary comparison trained the models on fixed ALU implementations. This follow-up asks whether they can construct new command and bit assignments. It reuses the frozen checkpoints and uses a fresh set of training-bank problems. It makes no change to the processor interface.

## Exact transformation

For a logic instruction, let the bit response be `F(X,Y)`. Choose a command state `C` equal to zero or one. Replace the response table with `F(X,Y) XOR C XOR P`, where `P` is the constant polarity used with arithmetic carry. At any protected position the output XOR can now take the current carry and polarity directly. The output remains `F` provided the state has the requested value. An unprotected position uses the ordinary enabled readout for its assigned command. The assignment can change the logic gates shared with the arithmetic transition.

We implement this constraint in two ways. The first gates the transition explicitly. The second moves its gates into opcode decoding. When a logic instruction must carry a zero across one bit, disable the generate term. When the instruction must carry a one, disable the kill term. Kill and generate are gated by disjoint operand conditions. The same argument applies to select, generate and suppress forms of the transition. A protected interval can start after an unprotected bit by explicitly forcing the next state. All arithmetic and flag instructions keep their transitions.

`state_transport.py` checks the laws on all one-bit inputs. Randomly placed protected intervals and command assignments then face whole-word BDD checks. Each measured graph also has a separate whole-word BDD check against its specification and the main experiment's mapped checks.

## Generation

Every guide gets the same 20 ancestors, including the historical submissions, the reference and the programs used by the fixed portfolios. The ancestors reflect earlier development. Every graph formed below consumes a slot, even if identical to a previous implementation. The guide uses expected area improvement under the 2 ns timing constraint. It has no access to measurements during generation.

1. Choose four different cofactor implementations among the ancestors. Form 16 programs by protecting every position. For each lineage try a command assignment that changes the fewest local cofactor entries, both with explicit gating and with the constraint in command decoding. Also try constant zero and constant one with the latter implementation.
2. Select four distinct implementations among those 16, allowing two per original program. Make four children of each. Use a protected suffix, prefix, both ends or the full word with an alternative XOR realization.
3. Choose four among the 32 generated programs with the same diversity rule. For each, change the assignment of one class of logic truth tables and switch where the gates enter the transition. A second child changes the boundary and the readout realization.

This generates 40 descendants after the 20 ancestors. The guide can be the joint neural predictor, the Gaussian kernel ridge predictor, the analytical blend or the matched shuffled-label neural predictor. To separate generation from selection, each of these four selectors gets the same three-report policy on every generated population. These interventions are paired. Equal graph hashes may share a measurement. The selectors only see their own past outcomes.

## Tests and falsification

Use the eight lexicographically smallest source digests in each of borrow, pass and bitclear within training indices 2600 through 2899. This gives 24 sources outside training, tuning, portfolio fitting, primary transfer and conditional transfer. Useful masks and seeds were designed after the earlier experiments. We set this protocol before any implementation outcomes in this new sample. A separate development smoke test uses the 38th development source. The scores, independent fallback, timing, uncertainty and proof requirements follow [the primary protocol](PROTOCOL.md).

The main arm uses the joint predictor for both generation and selection. Compare it to each other guide under the same joint selector. Compare it separately to the original frozen 60-candidate portfolio with the same joint selector, and to other selectors on that portfolio including the global and per-width exhaustive fitting controls. The unrestricted policy may select any ancestor. Report how often a generated graph is selected and how often one improves the reference. Do not credit the guide for gains from unmodified ancestors.

There are two diagnostic tests. First, restrict the common joint selector to non-ancestor programs for each guide. These scores measure the proposed mechanism under forced use. Second, take all three choices of the main arm and of its restricted counterpart. Remove the protected bits, keeping their assigned command inversions, local readout styles and carry topology. Measure these twins after all decisions. They have no effect on the reported decisions or rankings. The score difference estimates the contribution of the state constraints on the chosen programs. It cannot establish the effect of switching every circuit in a new family to this implementation. All intervals and sign tests in this follow-up are descriptive.

```bash
python3 "$S/state_transport.py" "$BANK" --limit 6
python3 "$S/transport_trial.py" "$BANK" "$RUN/final" "$RUN/fixed.json" "$RUN/state-dev" --smoke
python3 "$S/transport_trial.py" "$BANK" "$RUN/final" "$RUN/fixed.json" "$RUN/transport"
python3 "$S/transport_trial.py" "$BANK" "$RUN/final" "$RUN/fixed.json" "$RUN/transport" \
    --replay "$RUN/transport/transport.json.gz"
```

