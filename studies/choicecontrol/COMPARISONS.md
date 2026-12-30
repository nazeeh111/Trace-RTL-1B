# All control synthesis comparisons

The [study](README.md) selected `learned` on development. The [primary test](results/lock.json)
compares it with `hand` using up to three submissions. All other contrasts
are exploratory. The [summary](results/summary.json) includes every method
and the [replay guide](REPLAY.md) explains how to reproduce the scores.

## Savings from the fixed Shannon source

First and three are mean percentages saved per parent after source fallback.
Signed includes regressions before fallback. Smaller and larger count parents
whose best of up to three submissions beat or lost to the source before
fallback. Total area sums the selected circuits after fallback,
including each retained source. CPU columns are charged seconds per parent,
including setup and excluding independent verification. The first-submission
score uses the same search as the three-submission score.

The source area sums to 6088.208 over 192 parents.

| Arm | First | Three | Signed, three | Smaller | Larger | Total area | CPU mean | CPU max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `proxy` | 23.031% | 25.800% | 25.616% | 184 | 5 | 4309.200 | 4.49 | 8.97 |
| `policy` | 23.344% | 25.739% | 25.555% | 182 | 5 | 4311.594 | 4.48 | 8.85 |
| `search` | 23.308% | 25.688% | 25.520% | 182 | 4 | 4316.382 | 4.66 | 11.01 |
| `learned` | 23.342% | 25.679% | 25.533% | 182 | 4 | 4316.382 | 4.48 | 9.52 |
| `replicate` | 23.250% | 25.587% | 25.403% | 182 | 5 | 4318.776 | 4.49 | 8.82 |
| `wide` | 23.290% | 25.562% | 25.386% | 181 | 5 | 4324.894 | 4.89 | 13.50 |
| `paired` | 23.207% | 25.550% | 25.369% | 181 | 5 | 4321.436 | 4.47 | 9.11 |
| `feedback` | 23.422% | 25.544% | 25.398% | 182 | 4 | 4324.096 | 4.48 | 8.98 |
| `permuted` | 23.077% | 25.333% | 25.154% | 180 | 6 | 4339.790 | 4.49 | 8.86 |
| `scramble` | 22.663% | 25.197% | 25.004% | 181 | 6 | 4352.824 | 4.46 | 8.73 |
| `hand` | 22.987% | 25.131% | 24.972% | 182 | 5 | 4357.080 | 4.43 | 8.86 |
| `nearest` | 22.815% | 25.096% | 24.867% | 181 | 6 | 4353.356 | 4.40 | 9.15 |
| `joint` | 22.806% | 25.070% | 24.861% | 181 | 5 | 4358.410 | 4.43 | 8.54 |
| `aggregate` | 22.471% | 25.015% | 24.674% | 179 | 9 | 4381.020 | 4.44 | 8.18 |
| `static` | 23.290% | 24.982% | 24.834% | 181 | 4 | 4357.878 | 4.19 | 6.40 |
| `ordinary` | 22.733% | 24.946% | 24.743% | 181 | 6 | 4369.316 | 4.21 | 6.69 |
| `static_hand` | 22.832% | 24.903% | 24.687% | 179 | 7 | 4362.134 | 4.13 | 5.12 |
| `fixed` | 22.424% | 24.680% | 24.406% | 179 | 8 | 4376.764 | 4.05 | 4.74 |
| `orders` | 14.909% | 16.540% | 15.508% | 152 | 25 | 4910.094 | 3.95 | 4.20 |
| `catalog` | 14.820% | 16.125% | 13.280% | 156 | 29 | 4993.086 | 4.73 | 6.40 |

## Paired comparisons

Differences subtract the named control from `learned` in percentage points.
Positive means greater savings for `learned`. The intervals resample entire
families 20,000 times. The two-sided sign-flip calculation enumerates all
256 family sign patterns under symmetry. No multiplicity correction is applied.

| Control | Slots | Win, loss, tie | Difference | 95% family interval | Sign-flip p |
|---|---:|---|---:|---|---:|
| `hand` | 3 | 48, 21, 123 | +0.548 | [+0.205, +0.914] | 0.0234 |
| `hand` | 1 | 36, 29, 127 | +0.355 | [-0.076, +0.800] | 0.2188 |
| `wide` | 3 | 52, 49, 91 | +0.117 | [-0.213, +0.486] | 0.5547 |
| `wide` | 1 | 47, 50, 95 | +0.052 | [-0.579, +0.675] | 0.8750 |
| `nearest` | 3 | 49, 22, 121 | +0.583 | [+0.077, +1.044] | 0.0547 |
| `nearest` | 1 | 39, 34, 119 | +0.527 | [-0.148, +1.248] | 0.2188 |
| `joint` | 3 | 51, 22, 119 | +0.609 | [+0.090, +1.085] | 0.0625 |
| `joint` | 1 | 40, 33, 119 | +0.536 | [-0.115, +1.238] | 0.1953 |
| `replicate` | 3 | 30, 27, 135 | +0.092 | [-0.076, +0.272] | 0.3594 |
| `replicate` | 1 | 30, 23, 139 | +0.092 | [-0.356, +0.528] | 0.7109 |
| `permuted` | 3 | 45, 25, 122 | +0.346 | [+0.039, +0.676] | 0.0859 |
| `permuted` | 1 | 40, 36, 116 | +0.265 | [-0.535, +1.093] | 0.6016 |
| `scramble` | 3 | 54, 27, 111 | +0.482 | [+0.228, +0.765] | 0.0156 |
| `scramble` | 1 | 45, 28, 119 | +0.679 | [-0.037, +1.302] | 0.1016 |
| `proxy` | 3 | 32, 31, 129 | -0.121 | [-0.602, +0.358] | 0.6328 |
| `proxy` | 1 | 38, 27, 127 | +0.311 | [+0.084, +0.548] | 0.0391 |
| `aggregate` | 3 | 86, 60, 46 | +0.664 | [+0.071, +1.272] | 0.0938 |
| `aggregate` | 1 | 88, 62, 42 | +0.871 | [+0.107, +1.773] | 0.0938 |
| `catalog` | 3 | 157, 16, 19 | +9.554 | [+7.676, +11.539] | 0.0078 |
| `catalog` | 1 | 137, 26, 29 | +8.522 | [+6.252, +10.628] | 0.0078 |
| `feedback` | 3 | 30, 25, 137 | +0.135 | [-0.093, +0.375] | 0.3281 |
| `feedback` | 1 | 18, 22, 152 | -0.080 | [-0.545, +0.309] | 0.7812 |
| `fixed` | 3 | 84, 49, 59 | +0.999 | [+0.377, +1.643] | 0.0312 |
| `fixed` | 1 | 81, 50, 61 | +0.918 | [+0.326, +1.533] | 0.0312 |
| `orders` | 3 | 153, 25, 14 | +9.139 | [+4.174, +14.204] | 0.0156 |
| `orders` | 1 | 137, 30, 25 | +8.433 | [+3.485, +13.804] | 0.0312 |
| `ordinary` | 3 | 51, 15, 126 | +0.733 | [+0.256, +1.110] | 0.0312 |
| `ordinary` | 1 | 39, 27, 126 | +0.609 | [-0.007, +1.135] | 0.1016 |
| `paired` | 3 | 42, 30, 120 | +0.129 | [-0.098, +0.370] | 0.3828 |
| `paired` | 1 | 34, 32, 126 | +0.135 | [-0.518, +0.868] | 0.7578 |
| `policy` | 3 | 39, 29, 124 | -0.060 | [-0.301, +0.165] | 0.6641 |
| `policy` | 1 | 32, 33, 127 | -0.002 | [-0.663, +0.677] | 1.0000 |
| `search` | 3 | 57, 56, 79 | -0.009 | [-0.421, +0.400] | 0.9531 |
| `search` | 1 | 48, 57, 87 | +0.034 | [-0.397, +0.402] | 0.8906 |
| `static` | 3 | 83, 51, 58 | +0.697 | [+0.217, +1.279] | 0.0078 |
| `static` | 1 | 64, 52, 76 | +0.052 | [-0.570, +0.796] | 0.8984 |
| `static_hand` | 3 | 85, 50, 57 | +0.776 | [+0.356, +1.235] | 0.0234 |
| `static_hand` | 1 | 71, 54, 67 | +0.510 | [+0.009, +1.022] | 0.1250 |

## Paired differences by family

Each row averages 24 parents with up to three submissions per method.
The units are percentage points saved relative to each parent’s own source.

| Family | Learned vs hand | Learned vs wide | Replication vs hand |
|---|---:|---:|---:|
| `buckets` | +1.416 | +0.431 | +1.265 |
| `matching` | +0.079 | +0.791 | +0.316 |
| `precision` | +0.973 | -0.430 | +1.036 |
| `priority_grid` | +0.636 | -0.265 | +0.446 |
| `readiness` | -0.091 | -0.342 | -0.660 |
| `segments` | +0.223 | +0.004 | +0.467 |
| `serial` | +1.034 | +0.987 | +0.825 |
| `tokens` | +0.115 | -0.239 | -0.050 |
