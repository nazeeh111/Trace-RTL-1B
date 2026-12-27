# Can a learned continuation beat fixed search on another CPU family?

**The registered learned method lost to fixed search.** In this snapshot the primary `path` arm and 15 comparators have completed their mapped CPU decisions. Under the same ceiling of three submissions and 180 proposal CPU seconds per design, `path` saved 1.5541% across 16 CPU blocks. The fixed enumeration order `staticplan` saved 2.0805%. The difference was −0.5264 percentage points, with one win, four losses and eleven ties. Both methods faced the strongest verified timing-clean map among eight recipes. Each design gets equal weight. Failures or regressions yield zero savings.

The [registered protocol](PROTOCOL.md) and [all 50 programs](plan.json) were published [before fetching this RTL](https://github.com/nazeeh111/Trace-RTL-1B/commit/a9851d39048c57055467b299f4a89db4a3887085). We kept the primary arm after seeing these results. Other arms, physical checks and the non-CPU panels are in progress. The snapshot includes partial results and marks unobserved comparisons as pending. It does not establish a win over the coding agents or a routed advantage over the strongest search.

## Mapped CPU panel

Only five of 16 blocks cleared the initial checks. The [roster](roster.json) includes six AIGER export failures, one solver timeout, one default timing miss, two blocks with state and one with undefined behavior. The separately identified [serialization experiment](README.md) cannot change this denominator. The 11 corresponding zero scores account for every tie between `path` and `staticplan`. None of the five eligible comparisons tied.

| Method | First submission | Best of three | Strict wins | Proposal CPU s | Verification CPU s |
|---|---:|---:|---:|---:|---:|
| Learned continuation `path` | 1.3547% | 1.5541% | 4 | 198.28 | 251.45 |
| Same reranker with shuffled training prices | 1.2826% | 2.0353% | 4 | 207.57 | 244.37 |
| Same architecture with imitation targets | 0.8881% | 1.6473% | 4 | 197.97 | 276.52 |
| Without the conditional gate prior | 1.4318% | 1.7530% | 4 | 160.65 | 253.78 |
| Permuted conditional gate prior | 1.3547% | 1.3932% | 3 | 201.91 | 221.45 |
| Direct compact joint policy | 1.0116% | 1.8860% | 4 | 119.36 | 256.95 |
| V2 conditional policy | 1.2055% | 1.7599% | 4 | 165.46 | 258.75 |
| V2 with conditional branch disabled | 1.1640% | 2.0178% | 4 | 135.52 | 249.66 |
| Fixed local policy `classic` | 1.2489% | 1.4028% | 3 | 109.48 | 238.53 |
| Continuation and bounded enumeration `plan` | 1.3547% | 1.3547% | 3 | 208.05 | 230.67 |
| Fixed enumeration by cell cost | 1.5318% | 1.9871% | 5 | 110.80 | 259.24 |
| Fixed enumeration by consumption `staticplan` | 1.5318% | 2.0805% | 5 | 112.03 | 251.18 |

The times are CPU totals for this panel. Verification is charged standalone, including identical work reused between arms. The receipts report actual verification CPU separately. The reference portfolio, screening, loading and routing costs are separate. No GPU was used. The methods have equal proposal ceilings and different resource consumption. Neither the additional supervision nor the conditional weights demonstrated the required incremental gain. Comparing only with the default synthesis script would raise the primary score to 5.2827%.

The mean difference versus `staticplan` was negative on all three repositories with measured wins, and zero on the other two. It remained negative on each leave-one-repository-out subset. The exact two-sided paired sign-flip tail probability over five repository sums, three nonzero, was 0.25. This convenience panel has very limited resolution.

## What survived routing?

All four strict primary improvements survived two independent passes through the guarded OpenROAD flow. The final slack column gives the worst max-delay slack, in ns, under the fixed 2 ns contract. Areas are in µm² on Nangate45. Each comparator and candidate below repeated exactly under the [consistency checks](../../forge/physical.py).

| Block | Best map | Proposed map | Routed default | Routed best map | Routed proposal | Slack |
|---|---:|---:|---:|---:|---:|---:|
| Amber ALU | 641.858 | 621.376 | 863.702 | 863.702 | 752.248 | 0.031317 |
| RVX branch | 129.276 | 123.424 | 212.800 | 185.136 | 179.284 | 1.256076 |
| CVA5 barrel shifter | 424.270 | 384.370 | 690.004 | 1,236.102 | 533.862 | 1.155076 |
| CVA5 branch comparator | 120.232 | 110.922 | 194.712 | 175.294 | 165.984 | 1.299401 |

The fifth block, CVA5 `clz`, retained its original RTL. The proposed map occupied 59.318 against 58.254. `path` used 1,911.70 additional CPU seconds for the four physical comparisons with fresh verification, including 1,795.50 seconds of layout work. These are implementation results, with extracted timing and electrical checks. They do not cover hold closure, silicon or other process corners.

The registered routed score of 4.8867% is sensitive to selecting the reference before layout. On the shifter, `choices` led before placement and occupied substantially more area after repair and routing. Taking the smaller routed area of the two references on **each design** reduces the all-16 mean to **2.7503%**. Neither calculation searches all eight reference layouts. The [additional reference check](reference_routes.py) is exploratory. Other methods produced identical shifter and comparator outputs, including the conditional-prior removal control. The physical savings cannot be attributed to learning from these observations.

## Check the records

The [data-only receipts](receipts/primary.json.gz) omit source RTL, generated designs, prompts and unfiltered logs. Their canonical content digest is `b87635a944ab25f4b7ac536d399896c40debf8e1f13d84428f79a3b71ab14485`. The [derived report](receipts/primary-report.json) contains first and best decisions, costs, screening outcomes, repository effects, physical records and pending counts. `route` uses the registered mapped winner. `safer_route` takes the smaller savings against the two routed references. A method with pending entries has zero credit on those entries and is excluded from completed paired rankings.

```sh
python3 studies/independent/comparison.py --test
```

This replays the arithmetic and checks receipt consistency. It also tests rejection of modified proof fields, proposals, budgets and route timing. To verify a design independently, [reconstruct the inputs and repeat the tools](README.md). After the mapping and layout steps, use these commands with the same private directories. The new copy will have its own process measurements and digests.

```sh
python3 "$i/comparison.py" --dest "$d/summary" --build "$d/extra" "$d/layouts" --test
python3 "$i/reference_routes.py" "$b" "$d/extra" "$d/layouts" "$d/all-references" \
  "$platform" --nangate45-2ns --only extra11_barrel_shifter
```

