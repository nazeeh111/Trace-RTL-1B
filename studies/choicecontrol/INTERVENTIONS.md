# What changes when the writer takes a different action?

A completed controller has a single mapped area. Dividing that area
among instructions in proportion to a hand price leaves ambiguity about
which hidden corrections helped. A more specific question can be asked
at an actual decision in a partial program. With the same choices so far
and the same rule for completing the program, which of two legal actions
leads to a smaller implementation?

## Building the paired examples

The [teacher](counter_teacher.py) uses the same fitting origins as the
aggregate-cost writer. It builds a deterministic reference trajectory,
sometimes varying the fixed style by a hash of the origin. The mixture
uses a balanced price on half the hash buckets, a Shannon tree price on
one quarter and an edge price on the remaining quarter. No mapped result
is available when the interventions are selected.

The teacher tries to retain three different decisions per reference walk.
It favors an output, a context-dependent correction and a place where a
pending wire could be reused. Each decision has two or three options from
the same bounded local menu. Alternatives must be within 1.43 times the
best hand price plus 1.25 fee units. The first rival is the cheapest
structurally different option. For the next rival, the teacher favors
another operator or a different pattern of reuse or hidden correction.
A fixed rule resolves ties. Some reference walks have fewer options.

The reference and alternative share all decisions up to the fork. After
forcing one new action, the teacher resumes exactly the same deterministic
policy on the new set of obligations. Later decisions can change as a
consequence. Each completed AIG is independently checked on the full
table and mapped. Two different interventions can yield identical AIGs.
Those share a measurement and provide a tie. An intervention effect is
conditional on this particular rule for completing the program.

## A joint experiment before committing a new gate

The [observer](contrasts.py) examines each fresh child of an action.
Every occurrence of the child is complemented together. Only changes
intersecting the parent's current external care set are visible.
This calculation is exact for a new child. Reusing an existing pending
wire could affect other consumers, so it is excluded from this test.

For each child, try constants, signed inputs and signed lower-ranked
pending wires in its place. A substitute must preserve every visible
row. Keep at most three admissible substitutes for each child. Evaluate
their combinations inside the parent and compute the maximum total
hand price that can be omitted in this bounded experiment. The sum of
individually admissible omissions can exceed the joint limit. The
[three-input example](test_invariants.py) has this gap. It can omit
either of two gates, yet removing both flips the output on input 7.
The local `joint` diagnostic discounts 80% of the joint opportunity.

The opportunity is a feature, and it carries no permission to edit a
circuit. The next state recomputes genuine global observability. A
later branch may add consumers or eliminate a currently legal omission.

## Predicting the difference

The [paired model](fit_pairs.py) has 1,513 parameters in a network with
49 inputs, two ReLU layers of widths 24 and 12 and one scalar output.
Of its inputs, 34 describe the action and physical structure. The last
15 summarize row changes, visibility, conflicts, bypasses and joint
omissions. The masked fit zeros those 15 inputs throughout fitting and
inference. No technology tool is invoked by the [network](advantages.py).

Write $h_i$ for the hand price of option $i$ and
$s=0.9+0.085\min_i h_i$. The network predicts an adjustment $r_i$
in the interval $[-2,2]$. The pairwise training prediction is

$$
(h_i-h_j)/s + r_i-r_j .
$$

The training target is the difference between the two complete mapped
areas divided by $0.84s$, clipped to four units in either direction.
The loss combines a smooth absolute error, a direction term weighted
by the observed margin and a penalty on squared adjustments. At
direct inference the writer prices a shortlisted action by
$h_i+s(r_i-r_0)$, where action zero is the cheapest hand choice.
Unlisted options retain their original price. The trajectory adds the
same perturbations as the hand policy. No alternative is rolled out or
mapped to make the current selection. The full transfer panel uses the
same predicted difference as a priority for a single alternative walk.
See [planning](PLANNING.md) for how that walk is admitted.

The shuffled-label control permutes measured areas within a decision.
The analytical control substitutes the common cut-cover estimates for
measured area. A direct inference scramble redistributes model outputs
across a local menu. The final planning scramble permutes priorities
across all eligible questions in a walk. The [activation check](explain.py)
repeats a prediction at its saved intermediate state. In direct inference
it can also test whether setting the extra 15 error features to their
fitting means reverses a preference. Whole-circuit gains require the
separate end-to-end comparisons.

## What the diagnostic can establish

Five folds hold out two whole fitting generators at a time. The fitting
normalizer is rebuilt without those generators in each fold. A prediction
selects one measured continuation including the factual one, with no
fallback to the measured winner. Average regret is the selected area
minus the smallest area in the local comparison. Positive mean area
saved indicates improvement over the hand choice. Direction accuracy
excludes equal measured areas and counts a tied prediction as half.

The same reference program can contribute multiple decisions. The
diagnostic therefore tests local preference, and its rows should not
be treated as independent controller outcomes. Full synthesis can
compound or undo local effects. The external synthetic transfer panel
uses different generators and constructs entire controllers under
the ordinary three-submission rule.

## Observed coverage

The [training ledger](results/interventions.json.gz) has 960 factual
walks and 2,880 selected states. It records 8,605 options, including
5,725 deviations from the factual action. Of those deviations, 5,132
produced an AIG different from their own factual continuation. After
sharing repeated measurements, the total was 6,030 distinct AIGs.
Every map passed equivalence and the 2 ns setup check.

The [local audit](results/teacher.json) found 1,433 states with restricted
care. Across all options, 1,402 produced a provisional truth table that
differed from the demand outside its care set. The joint experiment found
a potential omission in 187 options. None of the recorded options lost
any of the individually admissible total when testing combinations. The
conflicting three-input example demonstrates a correctness hazard. The
fitting data do not establish a performance gain from detecting that
specific conflict.
