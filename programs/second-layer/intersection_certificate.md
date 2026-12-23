# The certificate for overlapping pieces

This note gives the argument behind `intersect_cert.py` and `verify_intersect.py`. They prove that in Example (2) of
Section 22 of the paper, with

    (p0, p+, p-) = (3/4, 1/8, 1/8),   (q0, q1, q2) = (17/40, 17/40, 3/20),

two pieces of the support of the Blackwell measure really intersect. No theorem of the paper uses this.

## Setting

- `M_y = D_y P^T` with `D_y = diag(e_0(y), e_1(y), e_2(y))` and `e_x(x+k) = q_k`; `F_y(b) = M_y b / |M_y b|_1`.
- `Δ` is the closed simplex, and `K`, the support of the Blackwell measure, is the attractor of `F_0, F_1, F_2`.
- Here `p+ = p-` and `q0 = q1`. So the reflection `R` that swaps `b_1` and `b_2` satisfies `R M_0 R = M_1` and
  `R M_2 R = M_2` (checked exactly). Hence `R K = K` and `R F_0(K) = F_1(K)`.

**Claim.** `F_0(K) ∩ F_1(K)` is not empty.

## Centres of projection

All entries of `M_y` are positive. For every `y`, `F_y^{-1}(Δ) = P^{-T}(Δ)`, because a positive diagonal matrix fixes `Δ`
(checked exactly). Let `D' = P^{-T}(int Δ)`. Then `Δ ⊂ D'` and `F_y(D') = int Δ`. So the set of centres
`𝒪 = P² \ D'` satisfies `F_y^{-1}(𝒪) ⊂ 𝒪`: if `F_y^{-1}(O)` were in `D'`, then `O` would be in `int Δ ⊂ D'`.

## Projection lemma

For `O` in `𝒪` let `Λ_a(O)` be the set of lines through `O` that meet `F_a(K)`, and `Λ(O)` the set of lines through `O` that
meet `K`. Hulls are taken in the interval of lines through `O` that meet `Δ`.

**Lemma.** Suppose that for every `O` in `𝒪` the union of the hulls of `Λ_0(O)`, `Λ_1(O)`, `Λ_2(O)` is connected. Then
`Λ(O)` is connected for every `O` in `𝒪`.

*Proof.* Take a line `ℓ` in the hull of `Λ(O)`. By hypothesis it lies in the hull of `Λ_a(O)` for some `a = a_1`. The map
`F_a^{-1}` sends the pencil at `O` monotonically onto the pencil at `O_1 = F_a^{-1}(O)`, which is in `𝒪`, and it sends `Λ_a(O)`
onto `Λ(O_1)`. So `F_a^{-1}(ℓ)` lies in the hull of `Λ(O_1)`. Repeat this to get `a_1, a_2, …`. For every `n` the line `ℓ` lies in
the hull of the set of lines through `O` that meet `F_{a_1…a_n}(K)`. These sets shrink to a point `p` of `K`, so `ℓ` is the line
through `O` and `p`, which is in `Λ(O)`. ∎

## What the programs check

1. **The hypothesis of the lemma.** Finitely many projective cells cover `𝒪`. Each cell is the cone spanned by three integer
   vectors. For each cell, and for at least two of the three pairs `{a, b}`, there are triangles `T_1, T_3 ⊂ F_a(Δ)` and
   `T_2, T_4 ⊂ F_b(Δ)` of level 6 with `det(g, t_1, t_2) ≥ 0` and `det(g, t_4, t_3) ≥ 0` for every generator `g` of the cell and all
   vertices `t_i` of `T_i`. The determinant is linear in each argument, so this holds for every centre in the cell. Hence, in the
   order of the pencil, a point of `F_a(K)` comes before a point of `F_b(K)` and the other way round, and the two hulls intersect.
   Two such pairs make the union connected. Cells inside the open cone over `D'` are discarded by an exact test.
   Result: 84 certified cells and 1 discarded cell form a complete partition of the projective plane.
2. **The mirror line.** Apply the lemma at the centre `F_0^{-1}([-2:1:1])`. The lines through `[-2:1:1]` are the lines
   `b_1 - b_2 = t`, so `{b_1 - b_2 : b ∈ F_0(K)}` is an interval. One triangle of `F_0` lies in `{b_1 < b_2}` and another one in
   `{b_1 > b_2}`; both are given by explicit words. So some `p` in `F_0(K)` has `p_1 = p_2`. Then `p = R p ∈ R F_0(K) = F_1(K)`. ∎

`intersect_cert.py` looks for the triangles with floating point numbers, but only exact integer determinants count as a
certificate. `verify_intersect.py` uses no floating point numbers. It rebuilds the cells from `intersect_cert_cells.json`,
checks that they form a complete partition, recomputes every triangle from its word and repeats all sign tests.

As a control, the model of Example (1), whose pieces are disjoint, is not certified: 1908 cells fail.
