# Search for the condensed directions

This file describes the procedure that implements step 2 of the Gaussian closure (Supplemental Material, Sec. S3.2): the initial conditions and the optimization that give the condensed directions $\bar w_a$. The code is in `th-code/theory_2FKR.py`.

## 1. Definitions

- $N$ hidden units, input dimension $N_0$, $P$ training examples $X\in\mathbb R^{P\times N_0}$ with labels $y$.
- $\lambda_0$, $\lambda_1$: prior precisions of the hidden weights and of the readouts. $T$: temperature.
- $K$: NNGP kernel. $Q$: bulk renormalization. $A(Q)=T\,\mathbb 1+QK/\lambda_1$.
- $\phi_a=\sigma(Xw_a/\sqrt{N_0})$: output pattern of the condensed unit $a$.
- $r_0=\sqrt{N_0/\lambda_0}$: typical norm of a prior unit.

In the sector with $m$ condensed units, $W=(w_1,\dots,w_m)$, the objective is

$$J_m(W,Q)=R_m(W;Q)-\frac{\lambda_0}{2}\sum_{a=1}^m\lVert w_a\rVert^2+\mathcal B_{N-m}(Q),$$

$$\mathcal B_n(Q)=\log\gamma_n(Q)-\frac12\left[\log\det A+y^\top A^{-1}y\right],$$

$$R_m(W;Q)=\frac12\,b^\top(\mathbb 1_m+M)^{-1}b-\frac12\log\det(\mathbb 1_m+M),\qquad b_c=\frac{\phi_c^\top A^{-1}y}{\sqrt{\lambda_1N}},\quad M_{cd}=\frac{\phi_c^\top A^{-1}\phi_d}{\lambda_1N}.$$

It is maximized jointly over $W$ and $Q$. Two derived quantities are used below:

$$u=(\mathbb 1_m+M)^{-1}b,\qquad f^*=\sum_{c=1}^m\frac{u_c\,\phi_c}{\sqrt{\lambda_1N}}.$$

$u$ are the condensed readouts in units of the prior standard deviation, and $f^*$ is the part of the labels explained by the condensed units.

## 2. One condensed unit ($m=1$)

### 2.1 Tilted objective

Some starts use an annealed objective in which the reward is multiplied by $\beta\ge1$:

$$J_\beta(w,Q)=\beta\,R_1(w;Q)-\frac{\lambda_0}{2}\lVert w\rVert^2+\mathcal B_{N-1}(Q).$$

The schedule is $\beta=8\to4\to2\to1$. Each stage starts from the result of the previous one, and the last stage is the true objective $J_1$. $Q$ is optimized together with $w$ at every stage. The first stage starts from the KR value $Q_0$.

### 2.2 Initial conditions

The Hebbian direction is

$$g=X^\top A^{-1}(y-f^*),$$

with $A=A(Q_0)$ and $f^*=0$ for $m=1$.

| family | initial $w$ | objective | number |
|---|---|---|---|
| (i) Hebbian, annealed | along $g$, norms $r_0$ and $r_0/4$ | $J_\beta$, annealed | 2 |
| (ii) random, annealed | drawn from the prior $\mathcal N(0,\mathbb 1/\lambda_0)$ | $J_\beta$, annealed | 2 |
| (iii) Hebbian, no tilt | along $g$, norms $r_0/2$, $r_0$, $2r_0$, $4r_0$ | $J_1$ | 4 |
| (iv) random, no tilt | drawn from the prior | $J_1$ | 32 |
| (v) hops | around the best solution found so far | $J_1$ | 12 |

- **Starting value of $Q$.** Every start of families (i) to (iv) begins from $Q=Q_0$. A hop begins from the $Q$ of the solution $w^\star$ that it perturbs.
- **Family (iv).** All 32 starts are relaxed for 80 iterations. They are ranked by the value of $J_1$ reached, and the best 8 are relaxed further (those already back at the prior are left as they are).
- **Family (v).** With $w^\star$ the best solution found by families (i) to (iv) that is not back at the prior, the start is $w=0.8\,w^\star+0.6\,\lVert w^\star\rVert\,\hat\xi$, with $\hat\xi$ a random unit vector. If the result is higher than $w^\star$ and is not back at the prior, it replaces $w^\star$ for the following hops. If all the starts of families (i) to (iv) are back at the prior, no hop is made.
- **Activations that are not odd** (for example ReLU). Families (i) and (iii) are run with both signs of $g$.

The total is 52 starts for an odd activation and 58 otherwise.

**Initial norms.** The norm of a start is fixed in advance and is not tuned. All norms are in units of $r_0=\sqrt{N_0/\lambda_0}$, the typical norm of a unit drawn from the prior.

- **Hebbian starts.** The start is $w=\pm\,s\,r_0\,g/\lVert g\rVert$, with $s$ taken from a fixed grid: $s\in\{1,\ 1/4\}$ for the annealed starts and $s\in\{1/2,\ 1,\ 2,\ 4\}$ for the starts without tilt. Every value of the grid is run.
- **Random starts.** Each component of $w$ is drawn from $\mathcal N(0,1/\lambda_0)$, so the norm is $\lVert w\rVert\simeq r_0$.
- **Hops.** The start has the norm of the current best solution, $\lVert w\rVert\simeq\lVert w^\star\rVert$.

The initial norm only sets where the relaxation begins. The norm of the solution is the one reached by the optimization, and the choice among the starts is made afterwards by the selection of Sec. 2.3.

### 2.3 Selection

1. Discard the solutions with $\lVert w\rVert^2<10^{-3}N_0/\lambda_0$ (the unit is back at the prior).
2. Rank the others by $J_1$ and go down the list, keeping the distinct solutions. Two solutions coincide if their directions have cosine of at least 0.98 (in absolute value for an odd activation).
3. The first 3 distinct solutions are kept, whichever family they come from. After that, a solution is kept only if it comes from families (i) to (iii), until 3 of the kept solutions come from these families. The solutions already among the first 3 count towards this number, also when a start of families (i) to (iii) reached the same solution as a start of another family. The candidates are therefore between 3 and 6.
4. Relax each candidate on $J_1(w,Q)$ (Sec. 4, final relaxation).
5. Accept a candidate only if

$$\frac{\lambda_0\lVert w\rVert^2}{N_0}>10^{-3}\qquad\text{and}\qquad\lvert u\rvert>3.$$

6. Candidates that end on the same solution (same $J_1$ and same $Q$) are counted once.

### 2.4 Choice of the sector

Steps 3 to 5 of the closure (fluctuations, bulk, $F$) are run on every accepted candidate. The test $\lvert u\rvert>3$ is repeated on the readouts averaged over the Gaussian $q$, and a candidate that fails it is discarded. Among the others, the one with the largest $F(1)$ defines the sector.

If no candidate is left, the sector $m=1$ is empty: the search stops and the result is KR.

## 3. Several condensed units ($m>1$)

A solution with $m$ units is built from a solution with $m-1$ units (the parent) by adding one unit.

### 3.1 Phase 1: the new unit

The $m-1$ directions of the parent, $W_{\rm old}$, are fixed. The new weight $w$ and $Q$ are optimized on

$$J_\beta(w,Q)=R_{m-1}(W_{\rm old};Q)+\beta\left[R_m(W_{\rm old},w;Q)-R_{m-1}(W_{\rm old};Q)\right]-\frac{\lambda_0}{2}\lVert w\rVert^2+\mathcal B_{N-m}(Q),$$

where only the marginal reward of the new unit is multiplied by $\beta$.

The starts are those of Sec. 2.2, with these changes:

- **Starting value of $Q$.** The starts begin from the $Q$ of the parent, in place of $Q_0$.
- **Hebbian direction.** $g=X^\top A^{-1}(y-f^*)$ is computed with $A$ and $f^*$ of the parent, so it uses the residual of the parent.
- **Copies.** For each unit of the parent, the new unit starts from that unit's weights with a multiplicative noise of 1% on every component, $w=w_c\,(1+0.01\,\xi)$ with $\xi$ standard Gaussian. Copies are relaxed without tilt ($\beta=1$). There are $m-1$ of them.

The hops of family (v) start from the best solution found by all the other starts, copies included. In the selection of Sec. 2.3, the copies count as part of families (i) to (iii).

### 3.2 Phase 2: all the units

The candidates for the new unit are selected as in Sec. 2.3. Each one is joined to the old units, and the $m$ vectors and $Q$ are relaxed together on $J_m(W,Q)$. The solution is accepted if every one of the $m$ units passes the two tests of Sec. 2.3. Solutions that coincide are counted once.

### 3.3 Choice of the sector

The closure is run on every accepted solution, from all the parents (Sec. 3.4). A solution is discarded if a readout averaged over $q$ has $\lvert u_a\rvert\le3$. Among the others, the one with the largest $F(m)$ defines the sector.

Units whose features $\phi_a$ have cosine above 0.9 in absolute value belong to the same basin (basins are the connected components of this relation). With $k_c$ units in basin $c$, the combinatorial factor in $F(m)$ is

$$\log\frac{N!}{(N-m)!\,\prod_ck_c!}+m\log2,$$

where the term $m\log2$ is present only for an odd activation.

### 3.4 Parents

The sector $m$ is built from up to two parents, taken among the solutions of the sector $m-1$ that passed the closure:

- the solution that defines the sector $m-1$;
- the solution with the next largest $F$, if its $F$ is close to the best one (Sec. 5).

Phases 1 and 2 are run for each parent, and all the solutions obtained compete on $F(m)$.

A third parent is added when needed. Call "simple chain" the solutions obtained from KR, sector after sector, using only families (i) to (iii) and the copies. If none of the two parents belongs to the simple chain, the best solution of the simple chain in the sector $m-1$ is used as an additional parent, and from it only families (i) to (iii) and the copies are run.

### 3.5 Backward moves

Two events give a candidate for a sector with fewer units:

- **A unit is not condensed after phase 2.** This applies when a solution is rejected in phase 2 because some units fail one of the two tests of Sec. 2.3, and its objective exceeds by a fixed margin (Sec. 5) the objective of the parent taken with the same number of bulk units, $N-m$. The units that pass both tests are then relaxed together in the sector with that number of units.
- **A unit is removed.** After a sector $m\ge2$ has been searched and established, each of its units is removed in turn and the remaining $m-1$ are relaxed together in the sector $m-1$.

In both cases the result is kept only if all its units pass the two tests of Sec. 2.3. It is then evaluated with the closure. It replaces the solution of its sector if its readouts averaged over $q$ have $\lvert u_a\rvert>3$ and its $F$ exceeds the current $F$ of that sector by more than a fixed threshold (Sec. 5).

When a sector is replaced, the search goes back to it. That sector is evaluated again with the new solution together with the previous ones, and all the higher sectors are rebuilt. A sector that is evaluated again after a backward move is not searched again, and the removal of one unit is not repeated for it. At most 20 backward moves are made in a run.

### 3.6 Stopping

The loop over $m$ stops when one of these holds:

- the sector has no accepted solution, or none that passes the test on the readouts averaged over $q$;
- the last 2 sectors both have $F$ below the best one;
- $m=12$.

The occupation is $m^*=\arg\max_mF(m)$ over the sectors found. All the observables are those of the sector $m^*$.

## 4. Optimizer

- **Method.** L-BFGS (memory 20) with exact gradients from automatic differentiation, in double precision.
- **Variables.** The weights and $\log Q$.
- **Linear algebra.** In the eigenbasis of $K$, where $A(Q)$ is diagonal for every $Q$.
- **Relaxation of a start.** At most 200 iterations. In the annealed starts this limit applies to each value of $\beta$. The screen of family (iv) uses 80 iterations.
- **Final relaxation** (step 4 of Sec. 2.3, phase 2, backward moves). At most 500 iterations, then restarted from the result with a fresh memory, up to 3 times, until the gain of a restart is negligible (Sec. 5).
- **Stall rule (ReLU only).** A relaxation also stops when the gain of the objective over the last 30 iterations is negligible (Sec. 5). It is not used with erf.
- **Random numbers.** Fixed seeds that depend only on the seed of the run (0) and on $m$.

## 5. Settings

These values are used for all the results of the paper. The last column is the command-line option of `th-code/main.py`, where there is one.

| quantity | value | option |
|---|---|---|
| annealing schedule $\beta$ | 8, 4, 2, 1 | |
| norms of the annealed Hebbian starts | $r_0$, $r_0/4$ | |
| random annealed starts | 2 | `--nRandom` |
| norms of the Hebbian starts without tilt | $r_0/2$, $r_0$, $2r_0$, $4r_0$ | |
| random starts without tilt | 32 (best 8 relaxed to convergence) | `--nDirect` |
| hops around the best solution | 12, cosine 0.8 | `--nHop` |
| candidates relaxed with all the units | 3, plus up to 3 from families (i) to (iii) | `--nJoint` |
| cosine above which two candidates coincide | 0.98 | |
| unit back at the prior if $\lambda_0\lVert w\rVert^2/N_0$ is below | $10^{-3}$ | |
| unit condensed if $\lvert u\rvert$ exceeds | 3 | `--thr` |
| cosine of the features above which two units share a basin | 0.9 | |
| parents of a sector | 2, with $F_{\rm best}-F<30$ | `--nParents` |
| threshold of a backward move | $\Delta F>5$ (at most 20 moves) | |
| margin over the parent for a rejected solution to give a backward candidate | $\Delta J>1$ | |
| restarts of the final relaxation stop when | $\Delta J<10^{-2}$ | |
| stall rule (ReLU only) | $\Delta J<10^{-3}$ in 30 iterations | |
| seed | 0 | `--seed` |
| sectors below the best $F$ before stopping | 2 | `--patience` |
| largest number of condensed units | 12 | `--maxM` |
| samples of the Gaussians | 96 | `--nSamples` |
