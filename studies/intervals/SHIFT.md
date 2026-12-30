# Exact cost of shifting a shared carry block by one

A single shift can save resources even when every path of individual edits must first add many of them. For a block of 16 outputs, the net saving is 4 distinct suffix intervals. Any path that never increases this count needs one step changing **at least 10 outputs**. A path restricted to individual edits needs **at least 4 extra intervals** at some point. With an allowance of 1, 2 or 3 extra intervals, the smallest possible maximum batch is respectively 7, 6 or 3.

Below is an exact formula for every power-of-two block. It permits arbitrary reversions. Its scope is the structural interval model of [the carry study](PROTOCOL.md), with two prescribed predecessors per changed output and all other blocks held fixed. It makes no assertion about the cost of a third choice, remapped library area or physical timing.

## Problem and result

Number the outputs within a block from 1 through $m=2^k$, with $k\ge2$. At output $j\ge2$ choose the original suffix $[1,j]$ or the shifted suffix $[2,j]$. Split a suffix after the largest power of two strictly smaller than its length, then split its two children by the same rule. A singleton costs zero. Each distinct nonsingleton interval costs one, regardless of how many outputs request it.

A state $S$ contains the indices using the shifted suffix. Start at the empty set and finish with all outputs except 1 shifted. One step changes any nonempty subset of choices. Its **size** is the number of changed outputs, including any that revert. A path's **peak** is its maximum resource count above the start. Its **total rise** is the sum of all positive step increases.

Write $p(n)$ for the population count of the nonnegative integer $n$ and $D(n)=n-p(n)$. For a nonnegative integer allowance $P$, define

$$
Q=\max\{q:0\le q\le m/2-1,\ D(q)\le P\}.
$$

**Theorem.** Among paths of peak at most $P$, the minimum possible largest step size is

$$
B(P)=\max\{1,\ m-k-1-P-Q\}.
$$

The same formula holds with a total-rise budget of $P$. In particular, $B(0)$ is the smallest maximum batch for a path that never increases cost.

| Outputs $m$ | Start | End | Batch if cost never rises | Minimum peak, serial | Minimum largest rise, serial |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 2 | 1 | 0 | 0 |
| 8 | 12 | 9 | 3 | 1 | 1 |
| 16 | 32 | 28 | 10 | 4 | 2 |
| 32 | 80 | 75 | 25 | 11 | 3 |
| 64 | 192 | 186 | 56 | 26 | 4 |
| 128 | 448 | 441 | 119 | 57 | 5 |

The first three rows can also be checked by enumerating all states. The larger rows describe general blocks in this model. The experiments that map complete datapaths use blocks of at most 16 outputs.

## Counting all intervals without constructing a circuit

For a family of prefixes with the same starting point, let $L$ be the longest requested length. Every complete aligned interval of length $2^a$, $a\ge1$, that fits in this longest prefix appears in its split tree. Indeed, a full power-of-two prefix is split into balanced halves. For another length the root separates its largest complete prefix and the remaining aligned suffix. Applying the same argument recursively covers exactly the complete aligned intervals. Their count is

$$
\sum_{a\ge1}\left\lfloor L/2^a\right\rfloor=L-p(L)=D(L).
$$

All other internal intervals lie on a rightmost chain of a requested prefix. Each has that prefix's own endpoint. For length $j$, there are $p(j)-1$ such intervals because each split removes the highest set bit until one bit remains. Prefixes with different endpoints cannot share any of these remaining intervals. The original and shifted families also share no nonsingleton interval. Their starting points have opposite parity, and any split that leaves a nonsingleton right child advances by an even length.

Let $t=\max(S\cup\{1\})$ and let $r$ be the largest output still using its original suffix, counting output 1 as unchanged. Write

$$
w_j = p(j-1)-p(j) = \nu_2(j)-1,
$$

where $\nu_2(j)$ counts trailing zero bits. Thus $w_j=-1$ for odd $j$ and $w_j\ge0$ for even $j$. The initial resource count is $km/2$, obtained by summing the population counts of all $k$-bit integers. The final count is $km/2-k$. Applying the prefix count separately to the two families gives the excess above the initial cost

$$
\Delta(S)=D(r)+D(t-1)-D(m)+\sum_{j\in S}w_j.
$$

Two cases are useful. When $m\notin S$, $r=m$ and

$$
\Delta(S)=D(t-1)+\sum_{j\in S}w_j.
\tag{1}
$$

When $m\in S$, all indices strictly above $r$ have changed. Their weights sum to $p(r)-1$ by telescoping. Since $D(m-1)-D(m)=-k$, this gives

$$
\Delta(S)=r-k-1+\sum_{j\in S,\ j<r}w_j.
\tag{2}
$$

## Lower bound at the first change of the last output

Consider the states $S$ immediately before and $U$ immediately after the first step that changes output $m$. Both have excess at most $P$. Let $t$ refer to $S$ and $r$ to $U$. Equation (1) bounds the number of useful negative weights before the step. At most $q=\lfloor(t-1)/2\rfloor$ odd outputs can have changed. Therefore

$$
P\ge\Delta(S)\ge D(t-1)-q=D(q).
$$

It follows that $q\le Q$, $t\le2Q+2$, and $S$ contains at most $Q$ odd outputs. Since $Q=D(Q)+p(Q)\le P+k-1$, we have $t\le P+k+1+Q$.

* If $r\le t$, every output strictly above $t$ changes in this step. Its size is at least $m-t\ge m-k-1-P-Q$.
* If $r>t$, the step must change all $m-r$ outputs above $r$. Let $a$ count the additional changes below $r$. In $U$ at most $Q+a$ odd outputs below $r$ can have changed from their original choice. Equation (2) gives $P\ge r-k-1-Q-a$. The step size is at least $m-r+a\ge m-k-1-P-Q$.

In either case the step changes at least one output. This proves the bound for any sequence, including one that revisits states. A total-rise bound also bounds the peak, so the same lower bound applies.

## A path attaining the bound

First suppose $P<m/2-k$. Change the odd outputs $3,5,\ldots,2Q+1$, one by one. After $q$ of them the excess is $D(q)$ by (1), a nondecreasing sequence. Put $r=P+k+1+Q$. Here $Q<m/2-1$, so $p(Q)\le k-2$ and $2Q+1<r<m$. Change all indices from $r+1$ through $m$ together. Equation (2) gives excess exactly $P$. This batch has size $m-r=B(P)$.

Finish by repeatedly changing the largest unchanged index $r$. If the next largest unchanged index is $r'<r$, the change in excess from (2) is

$$
r'-r-\sum_{r'<j<r}w_j\le -1.
$$

Thus cost strictly decreases after the batch. The peak and total rise are both exactly $P$.

For $P\ge m/2-k$, change all odd outputs from 3 through $m-1$ individually in increasing order, then output $m$, then the remaining even outputs in descending order. The first part reaches $D(m/2-1)=m/2-k$. Equation (2) gives one less after changing output $m$, and all subsequent steps decrease cost. This serial path meets both budgets and completes the proof.

At $m=16$ and $P=0$ one witness changes output 3, then outputs 7 through 16 together, then 6, 5, 4 and 2 individually. This is a second witness for the [enumerated ten-output bound](structural_paths.py).

## Other serial minima

The minimum serial peak and the minimum serial total rise are both $m/2-k$. The formula above forces a batch of at least two below this allowance. The minimum number of strictly rising serial steps is one for $m\ge8$ and zero for $m=4$. Change $m-1$ first, then $m$, then all smaller outputs in descending order. The first excess is $m-k-2$ and every later step decreases it.

The minimum possible **largest** serial rise is $k-2$. To see the lower bound, take the first step changing any $j\ge m/2$. Before it, $t\le m/2-1$. For $j<m$, equation (1) gives a step increase of $D(j)-1-D(t-1)$. For $j=m$, equation (2) gives $D(m-1)-1-D(t-1)$, since output $m-1$ is unchanged. Both are at least

$$
D(m/2)-1-D(m/2-2)=k-2.
$$

On the serial path that changes all odd outputs first, each positive increment is $D(q)-D(q-1)=\nu_2(q)$ with $1\le q\le m/2-1$. The largest is $k-2$. Thus this same path attains the peak, total-rise and largest-rise minima. Minimizing the number of rises can choose a different path.

## Reproduce the finite checks

The [checker](shift_frontier.py) uses the standard library. For $m=4,8,16$ it compares every state cost against explicit interval splitting, examines all threshold cuts by a Hamming distance transform, checks direct orders by dynamic programming and checks the serial and nonincreasing path limits with reversions. For the larger table rows it reconstructs the interval unions on sampled states and on every stated witness path. The proof above covers arbitrary block size.

```bash
d=studies/intervals
python3 "$d/shift_frontier.py" --check "$d/frontier.json"
python3 "$d/shift_frontier.py" --size 64 --peak 4
```

The single-size command evaluates the formula by binary search with no state enumeration. The returned witness first changes odd outputs through `odd_end`, then changes the range from `batch_start` through the last output together, then takes the remaining outputs one at a time from largest to smallest.
