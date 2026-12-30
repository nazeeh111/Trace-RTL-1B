# Choosing which gate to rebuild

A local price model has to predict a future it cannot observe. A second
way to use the same paired training data is to learn where to spend a
small number of extra continuations. The [released writer](single.py)
tries one deviation on each of eight walks. It keeps that deviation only
if the resulting circuit has fewer AND nodes. The earlier multi-edit and
neural forecast experiments below informed this design.

## Before constructing a rival branch

The [query model](opportunity.py) receives one rival action and its
feature difference from the current choice in the same state. It has 98
input slots, ReLU hidden layers of widths 24 and 12, and four scalar outputs.
For each direction of a change in area it predicts the probability of
the event and the mean conditional magnitude. Thus the writer can seek a
rare large improvement even when many rival actions are poor.

The [fit](fit_opportunity.py) uses the same action observations and area
normalization as the [direct intervention model](INTERVENTIONS.md).
For each direction the loss includes a binary classification term. For
a positive magnitude $d$ the conditional term is $e^z-dz$, where $z$ is
the predicted log magnitude. This term estimates a mean, and the
conditional samples use the measured direction. Training clips each
directional magnitude to four normalized units.

Write $A_0$ for the mapped area of the factual program and $A_i$ for
that of the rival. The ungated target uses $(A_0-A_i)/(0.84s)$, with
the price scale $s$ defined in [the paired fit](INTERVENTIONS.md).
The gated target replaces this difference with zero whenever the
rival uses at least as many ANDs. The model predicts a logit $a$ and
log magnitude $z$ for each sign. At inference let

$$
u_+=\sigma(a_+)e^{z_+},\qquad
u_-=\sigma(a_-)e^{z_-},\qquad
P=s(u_+-\lambda u_-).
$$

Here $P$ is the nomination priority. The gated versions use
$\lambda=1$. The ungated versions use $\lambda=0.25$ to discount losses
that the subsequent structural check might prevent. The implementation
clips logits to $[-8,8]$ and log magnitudes to $[-2.5,2]$ for inference.
The model estimates the consequences of a proposed action on the fitting
distribution. These scores carry no timing or equivalence guarantee.

The [development election](results/development/summary.json) selected
the gated, masked model. Its input scaler sets the last 15 coordinates
of both 49-element vectors to zero. This leaves 68 active channels and
2,728 stored network parameters, including 720 first-layer coefficients
that receive a constant zero. The model can still distinguish operator,
support, fanout, reuse, shared operands, hand fees and conflicting price
estimates. Observability still influences which actions are legal.

The policy sees no completed rival implementation at this point. It
specifies a target and the signed action to force, including any new
child obligations. Controllers using fixed priorities can select the
closest rival by hand cost, favor large subproblems, estimate a joint
omission or sample a random question. A scrambled run permutes the
learned priorities over the current list of rival actions.

## Earlier experiment with several deviations

The [planner](experiments.py) starts from deterministic walks with the
mixed, Shannon tree and edge prices. For each walk, it selects up to a
fixed number of rival actions from distinct states. For each question
it keeps all earlier choices, forces the selected action and asks the
same hand policy to complete the suffix. These temporary implementations
can be inspected by counting AIG gates, computing the analytical cover
or using a learned area forecast. The planner never asks ABC, Yosys or
OpenSTA for an intermediate measurement.

The optional [forecast](provisional.py) computes the error rows that
would result from bypassing individual AND gates in the provisional
graph. Every use of a given wire changes together. A bit-sliced evaluation
keeps these experiments disjoint. The features include the number of
visible errors, whether either operand can replace the output, and the
fraction of pins with contradictory adjacent rows. Thirty-five structural
and analytical features and 20 response features feed two hidden layers
of widths 24 and 12. The output is the estimated error in the analytical
cut-cover area per AIG node. A [separate fit](fit_forecast.py) trains it
on the original whole-program measurements, comparing absolute and
within-parent errors. The masked variant omits the 20 response features.

### After selecting several edits

A provisional completion with a strictly lower estimated cost nominates
its forced action for the new program. A new traversal applies nominated
changes in descending demand order. It computes the global care mask at
each current prefix. An old obligation may have disappeared. A previously
valid substitution may have become illegal. Only actions that remain
eligible at that point can be applied. The other choices follow the hand
policy at the new state.

The final program can combine several compatible changes and use gates
absent from every provisional completion. A receipt records the attempted
questions, the estimate for each temporary completion, the actions actually
applied and the full final trace. The recombination count compares the
final serialized AIG against the factual and all single-edit probes of that
walk. A changed AIG digest alone does not imply a novel internal function.
The separate [diagnostic](diagnostics.py) compares actual internal truth
tables, identifying complements and excluding visible signals.

## A single deviation per trajectory

The [single-deviation experiment](single.py) maintains the eight styles,
random seeds and analytical ranking used by the ordinary hand writer.
This controls a confound of the speculative experiment, where the three
deterministic styles explore fewer starting plans.

First record a complete hand walk. At a decision with at least two
nearby actions, keep the context if the chosen hand action was already
the cheapest before adding trajectory noise. This makes it possible to
use the same factual-choice convention as in fitting. A local network
or a fixed rule nominates one target and one exact rival action across
all such contexts. At nomination time no rival suffix has been built.

Then replay the same walk up to that target. Check the state, the original
action and its care set against the saved context. Force the rival action
and resume the same policy, including its pseudorandom stream. Retain the
branch only if its fixed admission score improves. A size check uses the
number of AND nodes. A mixed check uses 60% node count and 40% analytical
cover price. These interim checks never use measured physical results.

The fixed priorities include the negative hand-price gap, an impact
estimate and a joint bypass discount. Impact is $s$ minus one tenth
of the hand-price gap. The joint rule adds 80% of the estimated extra
fee saved by simultaneous bypasses to the negative gap. A learned
priority can use the direct predicted area difference or the two-part
query model. All these rules share the same set of questions, the
one-deviation budget and the final analytical ranking.

An [offline check](explain.py) recomputes the learned question priority
from retained numerical inputs. It compares the chosen target and action
with the impact rule's nomination on the same hand walk. This distinguishes
a change in which question was asked from an actual admission of the
resulting speculative circuit.

The [trajectory audit](trajectory_audit.py) also recovers discarded
branches. At each style it reconstructs the common walk and the actual
nomination of each policy. It checks the retained AIG, trace, node count,
cover estimate, priority and slot against the released submissions. It
never sends an extra candidate to a mapper. For a paired win or loss it
searches the other policy's walks for the winning graph, using the first
matching category in this order.

| Category | Where did the winning AIG also occur? |
|---|---|
| `retained` | Survived the other search, outside its submission cutoff |
| `factual` | A shared initial walk, displaced by a different branch |
| `probe` | Tried by the other search, then rejected |
| `exclusive` | Absent from all those walks and probes |

This accounting is symmetric. Each group's signed contribution divides
by the entire population, so the contributions sum to the observed
mean difference. A distinct AIG can implement the same internal truth
functions in a different order. The [internal-wire check](diagnostics.py)
compares the functions themselves up to complement.

## Disjoint-family query check

For a sharper diagnostic, consider only the three local decision states
recorded per fitting parent. Hold out two generators and train on the
other eight. Each of the five such fits sees training examples from
different families than the ones it is asked to improve. Each policy
gets one question per held-out parent. Admit the nominated branch if
its AND count is strictly smaller. Otherwise score the factual walk.
No mapped quantity enters either the learned priority at prediction
time or this admission rule. The oracle comparison can inspect all
measured labels before picking a question and still faces admission.

The [fold summary](results/query-validation.json) also evaluates
alternative question budgets, rankings and admission tests. The
[one-question receipt](results/query-decisions.json) stores all chosen
rival indices for each policy and a digest of each fold's predictions.
[query_replay.py](query_replay.py) recomputes counts and physical area
changes from these choices and the mapped intervention ledger.
Each difference is in Liberty area units with the original factual
walk as its reference. Whole-controller transfer instead uses the
percentage improvement over a fixed Shannon implementation. The
diagnostic compares a limited menu and cannot measure the full writer.
The folds share fitting sets and informed development.
