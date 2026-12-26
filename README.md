# Algebraic Distance Ceilings and Jacobian Tangency Obstructions in Group-Algebra Quantum CSS Codes

**Author:** Oleksandr Kiselov (Independent Researcher, Khmelnytskyi, Ukraine)
**Preprint (Zenodo v1.0.0):** DOI `10.5281/zenodo.25667139` (Concept DOI: `10.5281/zenodo.25667138`)

## Summary of Proved Results

1. **Theorem QEC-D (Basis-Independent Ceiling over F_2^r):** Single-component principal-ideal CSS codes over F_2[F_2^r] obey `d_Q <= 2^(w_gen - 3)` under any (even non-translation-invariant) change of stabilizer generators, via Nakayama's Lemma on the local ring `(R, J)`. Includes boundary correction `d_Q = max(2, 2^kappa)` (`E_8 -> [[16, 12, 2]]` at `kappa = 0`).
2. **Theorem QEC-E1 (Universal Multi-Block No-Go over F_2^r):** Arbitrary `t`-block translation-invariant CSS codes over F_2[F_2^r] remain trapped by a constant distance ceiling for any fixed check weight `w`.
3. **Theorem QEC-E2b (Weight-(2,4) Abelian 2-Group Ceiling):** Complementing the odd-weight `K = 0` parity law over 2-groups (Lin–Pryadko; Lee), every weight-(2,4) 2BGA code over any finite abelian 2-group satisfies `d_Q <= ord(h) <= exp(G)`.
4. **Theorems QEC-E3 & QEC-E3a–c (Sylow-2 Local Nilpotent Jacobian Decomposition & Maximal-Tangency Collapse):** Exact decomposition `F_2[G] ~= prod F_{2^{e_i}}[G_2]` explaining rigid `K = 12` locking across IBM BB `[[72,12,6]]`, `[[144,12,12]]`, `[[288,12,18]]`; exhaustive `mu_i <= 2` ceiling on `Z_4 x Z_2` (E3a); 5-orbit ban in `GF(16)` (E3b); and Maximal-Tangency Distance Collapse `d_Q <= 2|G_odd|/3` at `mu_i = 4` on `Z_4 x Z_4` (E3c).

## Reproducible Verification

```bash
pip install numpy
python3 verify_QEC_E_audit.py
```
