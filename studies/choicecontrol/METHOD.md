# Proving and pricing changes in a shared control circuit

This is a truth-table synthesis study for small combinational controllers.
Every control word is legal. Each output bit must be right on every input.
We ask whether learning which of several rival gates to try can improve a
controller on new generator families. Each trial builds a new suffix of
the program. The primary policies share the original walks, number of
trials, admission rule and ranking method. Only the nomination of a
rival gate differs. [Planning](PLANNING.md) describes the trained query
model, and [inference](INFERENCE.md) explains how to use it.

## When two safe edits conflict

Take three input bits and form two wires, $A=\bar x y$ and $B=\bar x z$.
Only $F=A B$ is visible. Replacing $A$ by $y$ is safe while $B$ keeps
$\bar x$. Replacing $B$ by $z$ is safe while $A$ keeps $\bar x$.
Putting both changes in one circuit fails on exactly one assignment,
$x=y=z=1$. The [executable example](test_invariants.py) accepts a single
deletion, computes the changed failure set and rejects the second deletion.

At each step the writer has a partially built circuit. An unresolved wire
$t$ temporarily supplies its exact specified bits. Force that one wire first
to zero and then to one. Let $E_0,E_1$ be the unions over all output ports of
the resulting sets of failing inputs. A replacement with truth set $h$ is
legal precisely when

$$ E_0\setminus h=\varnothing \qquad E_1\cap h=\varnothing . $$

A single simulation with the wire complemented obtains the same care set
$C=E_0\cup E_1$. The zero and one witnesses are $C\cap t$ and $C\setminus t$.
This identity holds for arbitrary reconvergence. Every subsequent decision
recomputes observability under the substitutions already committed. Induction
preserves the whole output relation. Final serialized circuits also receive
an independent scalar replay.

The induction assumes a deterministic, fully specified combinational
table. It starts with exact output demands. Defining a pending wire by
a legal expression preserves every visible output with its children
temporarily exact. A strict decrease in rank prevents a newly demanded
child from referring back to an earlier definition. The next induction
step therefore has the same precondition. Reusing a proof from a different
prefix would violate that argument.

## Constructing a hidden correction

A proposed signal $q$ predicts part of the demand. To build $q\land h$,
the predictor must cover every row in $E_0$. The correction $h$ must include
$E_0$ and exclude $E_1\cap q$. For XOR, the forced rows come directly from
the predictor's errors on $C$. A projected correction can forget a pin if
the rows forced high and low remain disjoint after dropping that pin. A
conflict gives a concrete pair of assignments that disproves this deletion.
The [projector](rewrite.py) explores multiple bounded deletion paths and
can produce several lower-support functions for the same required output.

Other choices include ordinary Shannon splits, signed differences, shared
nonlinear selectors, and one-sided corrections on unate cofactors. All
outputs use the same set of outstanding wires. An available lower-ranked
demand can serve as an operand without starting a second copy of its
subcircuit. A strict rank on support size and signed function prevents
cycles. The [response checker](responses.py) verifies every restricted
substitution again, in order. These searches carry no global optimality
guarantee.

## An initial writer trained from complete programs

The [model](fit.py) has 55 structural feature slots and 44 slots for features derived
from exact failures. They cover the pending wire and the three operand
positions of a proposed instruction. Features include error rates from
bypassing a slot with a pin or sibling and counts of contradictory
single-pin edges. No generator name, source order, library measurement or
fitting record identifier is supplied to the network.

An early development pilot favored masking all 44 extra channels at fit
and inference. This is the `aggregate` writer. Its 8,546 stored parameters include
2,816 first-layer coefficients with zero input. Structural features still
include support, cofactor estimates and complexity based on edge counts.
The solver still obtains exact failure masks to construct the menu, to
apply zero-cost links and to prove new gates. A separate fit allowed the
network to read the extra error features. Disabling state-dependent repairs
removes a different source of information. Exact Shannon, difference and
unate constructions remain legal there.
Labels, proposal legality and extra network inputs are three different
ways of receiving information.

Two ReLU layers of widths 64 and 32 feed two scalar predictions. One
estimates the local cost of committing an action. The second estimates
the additional work in the entire subprogram first introduced by that
action. The [decoder](design.py) uses these outputs before constructing the
remaining gates. Its choice creates new obligations, including hidden wires
whose values can differ from the provisional functions on unobserved rows.

Training has an aggregate measured area for each complete witness. Both
absolute errors and within-origin errors enter the loss. An auxiliary
allocation gives each instruction and the obligations first introduced by
it a fraction of total area proportional to their structural gate prices.
This is approximate credit. No true per-wire physical area is available.
The fit uses exact programs. A [bit-sliced replay](responses.py) flips each
wire separately in its own copy of the circuit. Exact downstream expansion
cannot change these responses because every unresolved wire already has
its final truth value. This shortcut is confined to the exact programs.

## Paired actions and speculative branches

[Paired interventions](INTERVENTIONS.md) measure what happens after
changing one action while the continuation rule remains fixed. The
[planning study](PLANNING.md) uses these differences to choose a hidden
wire or gate before paying for its proposed implementation.

## What changes across policies

The base hand writer charges the current operation, then sums estimates
for distinct new children. Its first trajectory balances the best Shannon
tree with a complexity estimate from arity, minority fraction and edge
counts. It discounts a child that other pending goals could also use.
Other trajectories vary this balance, cost perturbations and discounts.
The `ordinary` and `search` controls run 8 and 24 trajectories without
a second branch. The main comparison, `learned` against `hand`, allows
one deviation from each of the first 8 trajectories. The `wide` control
applies the same hand rule to 16 trajectories. These counts apply to
internal plans. All policies use the same three-submission budget.
Final submissions follow the analytical cover score except for the
earlier `catalog` search, which uses its own structural price.
No EDA implementation result influences that order.

For the older `aggregate` comparison, let $f$ denote the perturbed fee
of this operation and $r$ the sum of the child prices. A local prediction
$c$ and a continuation prediction $q$ change the action score from
$f+r$ to

$$
0.48(r+fc/0.84)+0.52(f+r)q/0.79 .
$$

This formula is evaluated before trajectory noise. For link instructions
there is no trainable term. The [implementation](design.py) records
the alternative hand choice at an identical state, menu and vector of
noise terms. It preferentially retains a switch that changes an internal
truth value relative to both the hand-preferred choice and the provisional
demand. Either option must agree on all externally observable rows.
This local contrast establishes that scores can affect construction.
The independent arm comparison is needed to assess the final area.

The aggregate model can also be trained on analytical cover costs or on
measured targets shuffled within each origin. Its inference scramble
reassigns paired estimates within each operator and state. The other
models use the more local interventions described in their linked notes.

## Scope and comparisons

The [generator](domain.py) binds whole named families to partitions before
drawing parameters. The 960 fit, 60 development and 192 test parents use
respectively 10, 3 and 8 families. The common duplicate filter drops
constant outputs, signed literal outputs, repeated or complemented output
columns, unused inputs and tables with fewer than three remaining outputs.
It excludes repeated signatures across all folds. A signature includes
sorted cofactor mass differences and edge disagreements, output minority
sizes and pairwise distances up to complement. It is unchanged by signed
pin and output permutations. A collision can remove distinct problems.
Distinct generator names do not guarantee independent elementary operations.

Each source is a structurally hashed lookup DAG in fixed pin order. All
methods receive the exact same output truth tables. An [ordered control](baselines.py)
finds the K best pin orders for an additive reduced decision-diagram price by
subset dynamic programming. Another fixed control searches a shared graph of
alternative gate recipes. Hand policies can use the same restricted repairs
and exact correctness tests as the learned writer. The common optional
[analytical cover](../../forge/phase/virtual.py) matches short signed cuts
to a cell library without consulting the verifier.

On development and test, each arm chooses at most three candidates before
any synthesis tool returns results for that parent. The common limit is
180 CPU seconds per arm and parent including proposal subprocesses and
the full process setup. An internal expiry can return control late.
The outer check discards an overrun. Separate verification time is logged.
The [mapping procedure](../../forge/order/map_cost.py) runs ABC on independent
AIG networks, checks mapped equivalence, sums cell areas, cross-checks
Yosys area and times all output endpoints with OpenSTA. Setup uses the
project's virtual 2 ns clock, 0.1 ns input and output delays, 0.05 ns input
transition and 5 fF load. Results are pre-layout estimates.

For a budget of one or three submitted candidates report the mean percentage
of source area saved, retaining the source whenever all available candidates
are worse, late, failed or missing. A failed source contributes zero.
Signed results also report increases in area before fallback. Paired
differences use the same parent in each arm. Descriptive intervals resample
families together across methods. With only eight test families they are
sensitive to the generators. This study cannot establish an effect on
unseen processors, routed area, or production hardware. Its small NumPy
writer is a separate research component.
