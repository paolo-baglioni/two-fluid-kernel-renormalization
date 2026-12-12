# Theory of Figure 3: derivation

What `replica.py` solves, derived from the model. Provenance: the setup (model, teachers, parameters, the idea of
KR bulk plus `m` condensed units) is that of the Letter, which had been read before deriving; no formula, number or
code was copied into the solver, and the repository's `th-code` was not opened.

## 1. Model

f(x) = N^-1/2 Σ_i v_i σ(w_i·x/√N0), with w_i ~ N(0, 1/λ0), v_i ~ N(0, 1/λ1) and likelihood N(y; f, T).
Inputs x ~ N(0, 1_N0); teacher y = g(η), η = Θᵀx ∈ R^k, ΘᵀΘ = 1_k.
Limit N0 → ∞ with N = N0 and P = α N0.

## 2. Sector with m condensed units

Choose m units and write their readouts v_a = c_a √N, so that they contribute Σ_a c_a σ(h_a), h_a = w_a·x/√N0.
Their readout prior costs exp(-N λ1 |c|²/2), which is extensive.

**Bulk (the only closure).** The other N − m units are treated by kernel renormalization: a Gaussian process of
kernel Q K/λ1, K the NNGP kernel, where N Q ~ χ²_N. This gives a weight exp[-(N/2)(Q − 1 − log Q)].
Corrections from N − m vs N are O(1) in the exponent.

**Gaussian equivalence.** For isotropic inputs at P ∝ N0, with u ~ N(0, 1/λ0),

    K ≃ κ0² 11ᵀ + κ1 XXᵀ/N0 + κ* 1,   κ0 = E σ(u),  κ1 = (E σ'(u))²/λ0,  κ* = E σ(u)² − κ0² − κ1.

So the bulk output is  b0 + s h_0 + noise of variance Q κ*/λ1, where h_0 = w_0·x/√N0, w_0 ~ N(0, 1),
s² = Q κ1/λ1. The constant mode b0 has an O(1) prior cost against an O(N0) likelihood: it is a free variable
(it vanishes for erf).

Hence, with d = m + 1 student vectors (w_0, w_1..w_m), a generalized linear model with channel

    y | h ~ N( b0 + Σ_a c_a σ(h_a) + s h_0 ,  T_Q ),     T_Q = T + Q κ*/λ1,

and, since Q, c, b0 are finitely many scalars,

    Φ_m = max_{Q,c,b0} [ −(Q − 1 − log Q)/2 − λ1 |c|²/2 + lim (1/N0) E_data log Z_GLM(Q, c, b0) ].

## 3. Replicas, symmetric ansatz

Order parameters (d-dimensional): teacher overlap M = WᵀΘ/√N0 (d×k), self overlap R, inter-replica overlap q,
V = R − q, S = q − MMᵀ. Prior precision Λ = diag(1, λ0, …, λ0).

*Entropy.* The volume of n replicas with given overlaps is det(Gram conditional on Θ)^{N0/2}. The conditional Gram
matrix has V + S on the diagonal blocks and S elsewhere, so log det = (n−1) log det V + log det(V + nS). Adding the
Gaussian prior and letting n → 0:

    G_S = ½ [ log det V + tr V⁻¹S + d + log det Λ − tr Λ(V + q) ].

*Energy.* Replica fields are h = ω + V^{1/2} z, with ω = M η + S^{1/2} ζ:

    G_E = E_{η,ζ} log ∫ Dz N( g(η); b0 + c·σ(h_c) + s h_0, T_Q ).

Φ_m = max_{Q,c,b0} [ −(Q−1−log Q)/2 − λ1|c|²/2 + extr_{M,q,V} (G_S + α G_E) ].

## 4. Stationarity

Let f = ∂_ω log Z and H = ∂²_ω log Z at fixed η. By Gaussian integration by parts and Price's theorem,
∂G_E/∂q = E[H]/2, ∂G_E/∂V = E[H + ffᵀ]/2, ∂G_E/∂M|_q = E[fηᵀ] − E[H] M. Therefore

    V = (Λ + V̂)⁻¹,   M = V M̂,   q = MMᵀ + V q̂ V,
    V̂ = −α E[H],     q̂ = α E[ffᵀ],     M̂ = α (E[fηᵀ] − E[H] M),

    (1 − 1/Q)/2 = α ∂_Q G_E,     λ1 c = α ∂_c G_E,     ∂_b0 G_E = 0.

## 5. Evaluating G_E

h_0 enters linearly. Conditionally on h_c it is Gaussian with mean ω_0 + β(h_c − ω_c), β = V_0c V_cc⁻¹, and
variance v = V_00 − β V_c0, so it integrates out exactly:

    Z = ∫ dh_c N(h_c; ω_c, V_cc) N(e'; 0, τ),   e' = g(η) − b0 − s ω_0 − c·σ(h_c) − sβ(h_c − ω_c),   τ = T_Q + s² v.

The remaining m-dimensional integral is done in closed form for relu (a truncated Gaussian on each side of the kink)
and by the trapezoidal rule for erf. The outer Gaussian average is taken in the order η → ω_c|η → ω_0|η,ω_c
(the relu teacher's kink is split exactly). All derivatives are posterior moments of z and e'.

## 6. Observables

For a network drawn from the posterior, a new input has (h_0, h_c, η) centred Gaussian with covariance
[[R, M], [Mᵀ, 1]], and the non-linear part of the bulk is independent noise:

    test loss = E [ g(η) − b0 − c·σ(h_c) − s h_0 ]² + Q κ*/λ1.

This is the quantity the sampler stores in `testLoss.npy` (error of a sampled network, not of the posterior mean).
Readout of unit a: c_a. Its cosine with teacher direction j: M_aj/√R_aa.

## 7. Which sector

F(m) = log binom(N, m) + N0 (Φ_m − Φ_0). The binomial is O(log N), so as N0 → ∞ the posterior is in the sector of
largest Φ_m; transitions are the crossings Φ_m = Φ_m' of the two largest Φ. Each branch is followed downwards in α as long as the
solver converges to a condensed solution. The lowest such load is an upper bound on the spinodal: below it the
iteration may fail to converge before the condensate vanishes, and locating the fold would need a solver that can
follow it (e.g. continuation in arclength), which is not implemented.

## 8. Approximations and what is checked

Assumed: kernel renormalization of the bulk, Gaussian equivalence, replica symmetry, N0 → ∞.

`tests/test_theory.py` checks: analytic derivatives against finite differences; stationarity of Φ at the solutions;
convergence under grid refinement; sector m = 1 with c = 0 equal to m = 0; the exact local stability
Φ_1(c) − Φ_0 → −λ1 c²/(2Q); and m = 0 against kernel renormalization computed directly on random data with the
exact NNGP kernel (no replicas, no Gaussian equivalence). The condensed sectors have no independent check other
than the HMC simulations.
