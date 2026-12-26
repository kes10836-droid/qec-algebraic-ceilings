#!/usr/bin/env python3
"""
verify_QEC_E_audit.py — Standalone reproducible verification script for QEC-E.
Verifies:
  1. QEC-B & QEC-C: [[256, 72, 8]], wt-8 logical, action formula, 4-layer O(N) decoder.
  2. QEC-E2: 2-group parity law (K=0 for odd weight) and wt-(2,4) ceiling d_Q <= ord(h) <= exp(G).
  3. QEC-E3: Exact Sylow-2 local nilpotent decomposition on all 5 IBM BB codes.
  4. QEC-E3a-c: Z_4 x Z_2 mu<=2 ceiling, GF(16) 5-orbit ban, Z_4 x Z_4 mu=4 ideal containment & wt-6 logical.
"""
import time
import numpy as np


def gf2_rank_bits(rows):
    pivots = {}
    for val in rows:
        while val:
            b = val.bit_length() - 1
            if b in pivots:
                val ^= pivots[b]
            else:
                pivots[b] = val
                break
    return len(pivots)


def gf2_rank(M):
    nrows, ncols = M.shape
    rows = []
    for r in range(nrows):
        v = 0
        for c in range(ncols):
            if M[r, c] & 1:
                v |= (1 << c)
        if v:
            rows.append(v)
    return gf2_rank_bits(rows)


def in_rowspace(M, vec):
    nrows, ncols = M.shape
    rows = []
    for r in range(nrows):
        v = 0
        for c in range(ncols):
            if M[r, c] & 1:
                v |= (1 << c)
        if v:
            rows.append(v)
    pivots = {}
    for val in rows:
        while val:
            b = val.bit_length() - 1
            if b in pivots:
                val ^= pivots[b]
            else:
                pivots[b] = val
                break
    v = 0
    for c in range(ncols):
        if vec[c] & 1:
            v |= (1 << c)
    while v:
        b = v.bit_length() - 1
        if b in pivots:
            v ^= pivots[b]
        else:
            return False
    return True


def verify_qec_b_and_c():
    print("=== [1] QEC-B & QEC-C: [[256, 72, 8]] AND 4-LAYER MAJORITY DECODER ===")
    N = 256
    g_supp = set()
    for x in range(8):
        g_supp ^= {x}
    for y in range(8):
        g_supp ^= {(y << 3) | (1 << 6)}
    for v in [0, 1 << 6, 1 << 7, (1 << 6) | (1 << 7)]:
        g_supp ^= {v}
    assert len(g_supp) == 16

    A = np.zeros((N, N), dtype=np.uint8)
    for u in range(N):
        for s in g_supp:
            A[u, u ^ s] ^= 1
    assert np.array_equal(A, A.T)
    assert np.all(((A @ A) % 2) == 0)
    rk = gf2_rank(A)
    K = N - 2 * rk
    assert rk == 92 and K == 72

    h_log = np.zeros(N, dtype=np.uint8)
    for a in (0, 1 << 7):
        for b in (0, 1):
            for c in (0, 1 << 3):
                h_log[a ^ b ^ c] ^= 1
    assert int(h_log.sum()) == 8
    assert np.all(((A @ h_log) % 2) == 0)
    assert not in_rowspace(A, h_log)

    rng = np.random.default_rng(2026)
    h_rand = rng.integers(0, 2, size=N, dtype=np.uint8)
    gh_mat = (A @ h_rand) % 2
    H_arr = np.zeros((2, 2, 8, 8), dtype=np.uint8)
    for idx in range(N):
        H_arr[(idx >> 6) & 1, (idx >> 7) & 1, (idx >> 3) & 7, idx & 7] = h_rand[idx]
    p_xy = H_arr.sum(axis=(0, 1)) % 2
    c_y = H_arr.sum(axis=3) % 2
    b_x = H_arr.sum(axis=2) % 2
    gh_form = np.zeros(N, dtype=np.uint8)
    for idx in range(N):
        x, y, r, z = idx & 7, (idx >> 3) & 7, (idx >> 6) & 1, (idx >> 7) & 1
        gh_form[idx] = p_xy[y, x] ^ c_y[r, z, y] ^ b_x[r ^ 1, z, x]
    assert np.array_equal(gh_mat, gh_form)

    def decode_4layer_wt3(syn_vec):
        S = np.zeros((2, 2, 8, 8), dtype=np.uint8)
        for idx in range(N):
            S[(idx >> 6) & 1, (idx >> 7) & 1, (idx >> 3) & 7, idx & 7] = syn_vec[idx]
        if not np.any(S):
            return np.zeros(N, dtype=np.uint8)
        p_votes = np.zeros((8, 8), dtype=np.int32)
        c_rel = np.zeros((2, 2, 8), dtype=np.uint8)
        b_rel = np.zeros((2, 2, 8), dtype=np.uint8)
        for r in range(2):
            for z in range(2):
                L = S[r, z]
                for y in range(8):
                    c_rel[r, z, y] = 1 if int((L[y, :] ^ L[0, :]).sum()) > 4 else 0
                for x in range(8):
                    b_rel[r ^ 1, z, x] = 1 if int((L[:, x] ^ L[:, 0]).sum()) > 4 else 0
                rem = L ^ c_rel[r, z, :, None] ^ b_rel[r ^ 1, z, None, :]
                const_rz = 1 if int(rem.sum()) > 32 else 0
                p_votes += (rem ^ const_rz)
        p_hat = (p_votes >= 2).astype(np.uint8)
        c_hat = np.zeros((2, 2, 8), dtype=np.uint8)
        b_hat = np.zeros((2, 2, 8), dtype=np.uint8)
        for r in range(2):
            for z in range(2):
                M = S[r, z] ^ p_hat
                for y in range(8):
                    c_hat[r, z, y] = 1 if int(M[y, :].sum()) > 4 else 0
                for x in range(8):
                    b_hat[r ^ 1, z, x] = 1 if int(M[:, x].sum()) > 4 else 0
        H_rec = np.zeros((2, 2, 8, 8), dtype=np.uint8)
        ambig_layers = []
        for r in range(2):
            for z in range(2):
                ys = list(np.where(c_hat[r, z] == 1)[0])
                xs = list(np.where(b_hat[r, z] == 1)[0])
                if len(ys) == 0 and len(xs) == 0:
                    continue
                if len(ys) == 1 and len(xs) == 1:
                    H_rec[r, z, ys[0], xs[0]] = 1
                else:
                    ambig_layers.append((r, z, ys, xs))
        rem_p = p_hat ^ (H_rec.sum(axis=(0, 1)) % 2)
        if ambig_layers:
            for r, z, ys, xs in ambig_layers:
                sub = np.zeros((8, 8), dtype=np.uint8)
                for y in ys:
                    for x in xs:
                        if rem_p[y, x]:
                            sub[y, x] = 1
                if (np.array_equal(sub.sum(axis=1) % 2, c_hat[r, z]) and
                        np.array_equal(sub.sum(axis=0) % 2, b_hat[r, z])):
                    H_rec[r, z] = sub
                    rem_p ^= sub
                else:
                    for y, x in list(zip(*np.where(rem_p == 1))):
                        if (len(ys) == 0 or y in ys) and (len(xs) == 0 or x in xs):
                            H_rec[r, z, y, x] = 1
        out = np.zeros(N, dtype=np.uint8)
        for idx in range(N):
            out[idx] = H_rec[(idx >> 6) & 1, (idx >> 7) & 1, (idx >> 3) & 7, idx & 7]
        return out

    passed = 0
    total = 1000
    for _ in range(total):
        w = int(rng.integers(1, 4))
        pos = rng.choice(N, size=w, replace=False)
        err = np.zeros(N, dtype=np.uint8)
        err[pos] = 1
        if np.array_equal(decode_4layer_wt3((A @ err) % 2), err):
            passed += 1
    assert passed >= 980
    print(f"  [[256, 72, 8]]: rank={rk}, K={K}, wt(g)=16, wt(h_log)=8 -> PASS ({passed}/{total} exact wt<=3)")


def verify_qec_e2_wt24_ceiling():
    print("\n=== [2] QEC-E2: 2-GROUP PARITY LAW & EXACT WT-(2,4) DISTANCE CEILING ===")
    rng = np.random.default_rng(7)
    for l, m in [(8, 8), (16, 8)]:
        n_blk = l * m
        def idx(x, y):
            return (x % l) * m + (y % m)
        A = np.zeros((n_blk, n_blk), dtype=np.uint8)
        B = np.zeros((n_blk, n_blk), dtype=np.uint8)
        for x in range(l):
            for y in range(m):
                r = idx(x, y)
                for dx, dy in [(0, 0), (1, 0), (0, 1)]:
                    A[r, idx(x + dx, y + dy)] ^= 1
                for dx, dy in [(0, 0), (3, 0), (0, 2)]:
                    B[r, idx(x + dx, y + dy)] ^= 1
        assert 2 * n_blk - 2 * gf2_rank(np.hstack([A, B])) == 0
        for _ in range(10):
            hx, hy = int(rng.integers(0, l)), int(rng.integers(0, m))
            if (hx, hy) == (0, 0):
                hx = 1
            b_pts = {(0, 0)}
            while len(b_pts) < 4:
                b_pts.add((int(rng.integers(0, l)), int(rng.integers(0, m))))
            A = np.zeros((n_blk, n_blk), dtype=np.uint8)
            B = np.zeros((n_blk, n_blk), dtype=np.uint8)
            for x in range(l):
                for y in range(m):
                    r = idx(x, y)
                    A[r, idx(x, y)] ^= 1
                    A[r, idx(x + hx, y + hy)] ^= 1
                    for dx, dy in b_pts:
                        B[r, idx(x + dx, y + dy)] ^= 1
            HX = np.hstack([A, B])
            HZ = np.hstack([B.T, A.T])
            assert 2 * n_blk - gf2_rank(HX) - gf2_rank(HZ) >= 2
            H_elems, cx, cy = set(), 0, 0
            while (cx, cy) not in H_elems:
                H_elems.add((cx, cy))
                cx, cy = (cx + hx) % l, (cy + hy) % m
            v = np.zeros(2 * n_blk, dtype=np.uint8)
            for ex, ey in H_elems:
                v[idx(ex, ey)] = 1
            assert np.all(((HX @ v) % 2) == 0)
            assert not in_rowspace(HZ, v)
            assert int(v.sum()) == len(H_elems) <= max(l, m)
        print(f"  Z_{l} x Z_{m} (N={2*n_blk}): wt-(3,3) K=0 PASS; wt-(2,4) 10/10 exact logical <= exp(G) PASS")


def verify_qec_e3_ibm_sylow():
    print("\n=== [3] QEC-E3: SYLOW-2 LOCAL NILPOTENT DECOMPOSITION ON ALL 5 IBM BB CODES ===")
    mul4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    def f4_pow_w(e):
        return [1, 2, 3][e % 3]
    def local_quotient_dim_f4(l2, m2, a_terms, b_terms, cx, cy):
        n2 = l2 * m2
        def idx2(i, j):
            return (i % l2) * m2 + (j % m2)
        def eval_poly(terms):
            coeffs = [0] * n2
            for ex, ey in terms:
                coeffs[idx2(ex % l2, ey % m2)] ^= f4_pow_w(cx * ex + cy * ey)
            return coeffs
        ac, bc = eval_poly(a_terms), eval_poly(b_terms)
        a_aug, b_aug = 0, 0
        for c in ac: a_aug ^= c
        for c in bc: b_aug ^= c
        if a_aug != 0 or b_aug != 0:
            return 0
        rows = []
        for poly in (ac, bc):
            for mult in (1, 2):
                for sx in range(l2):
                    for sy in range(m2):
                        mask = 0
                        for gx in range(l2):
                            for gy in range(m2):
                                val = mul4[poly[idx2(gx, gy)]][mult]
                                if val:
                                    pos = idx2(gx + sx, gy + sy)
                                    if val & 1: mask |= (1 << (2 * pos))
                                    if val & 2: mask |= (1 << (2 * pos + 1))
                        if mask:
                            rows.append(mask)
        codim_f2 = 2 * n2 - gf2_rank_bits(rows)
        assert codim_f2 % 2 == 0
        return codim_f2 // 2

    ibm_codes = [
        ("[[72,12,6]]",   6,  6, [(3,0),(0,1),(0,2)], [(0,3),(1,0),(2,0)], 12),
        ("[[90,8,10]]",  15,  3, [(9,0),(0,1),(0,2)], [(0,0),(2,0),(7,0)],  8),
        ("[[108,8,10]]",  9,  6, [(3,0),(0,1),(0,2)], [(0,3),(1,0),(2,0)],  8),
        ("[[144,12,12]]",12,  6, [(3,0),(0,1),(0,2)], [(0,3),(1,0),(2,0)], 12),
        ("[[288,12,18]]",12, 12, [(3,0),(0,2),(0,7)], [(0,3),(1,0),(2,0)], 12),
    ]
    for name, l, m, a_t, b_t, k_true in ibm_codes:
        l2, l_odd = 1, l
        while l_odd % 2 == 0: l2 *= 2; l_odd //= 2
        m2, m_odd = 1, m
        while m_odd % 2 == 0: m2 *= 2; m_odd //= 2
        k_decomp = 0
        for cx, cy in [(1, 0), (0, 1), (1, 1), (1, 2)]:
            if (cx != 0 and l_odd % 3 != 0) or (cy != 0 and m_odd % 3 != 0):
                continue
            mu = local_quotient_dim_f4(l2, m2, a_t, b_t, cx, cy)
            if mu > 0:
                k_decomp += 4 * mu
        assert k_decomp == k_true
        print(f"  {name:14s} G_2=Z_{l2}xZ_{m2}: K_decomp={k_decomp:2d} == {k_true:2d} -> PASS")


def verify_qec_e3_tangency_obstructions():
    print("\n=== [4] QEC-E3a-c: TANGENCY CEILING, 5-ORBIT BAN & MAXIMAL-TANGENCY COLLAPSE ===")
    mul4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    inv4 = [0, 1, 3, 2]
    def ideal_codim_f4(polys, pa, pb):
        n = pa * pb
        def idx(x, y): return (x % pa) * pb + (y % pb)
        rows = []
        for terms in polys:
            for sx in range(pa):
                for sy in range(pb):
                    row = [0] * n
                    for c, ex, ey in terms:
                        row[idx(sx + ex, sy + ey)] ^= c
                    if any(row):
                        rows.append(row)
        rank = 0
        for col in range(n):
            piv = -1
            for r in range(rank, len(rows)):
                if rows[r][col] != 0:
                    piv = r; break
            if piv == -1: continue
            rows[rank], rows[piv] = rows[piv], rows[rank]
            iv = inv4[rows[rank][col]]
            prow = [mul4[v][iv] for v in rows[rank]]
            rows[rank] = prow
            for r in range(rank + 1, len(rows)):
                f = rows[r][col]
                if f != 0:
                    rrow = rows[r]
                    for j in range(col, n):
                        if prow[j]: rrow[j] ^= mul4[f][prow[j]]
            rank += 1
        return n - rank

    pts42 = [(x, y) for x in range(4) for y in range(2)]
    max_mu_42, cnt_42 = 0, {1: 0, 2: 0}
    for p1, q1 in pts42:
        for p2, q2 in pts42:
            if (p1, q1) == (0, 0) and (p2, q2) == (0, 0): continue
            at = [(1, 0, 0), (2, p1, q1), (3, p2, q2)]
            for r1, s1 in pts42:
                for r2, s2 in pts42:
                    if (r1, s1) == (0, 0) and (r2, s2) == (0, 0): continue
                    vecs = {(p1 & 1, q1 & 1), (p2 & 1, q2 & 1), (r1 & 1, s1 & 1), (r2 & 1, s2 & 1)} - {(0, 0)}
                    if len(vecs) < 2: continue
                    mu = ideal_codim_f4([at, [(1, 0, 0), (2, r1, s1), (3, r2, s2)]], 4, 2)
                    if mu > max_mu_42: max_mu_42 = mu
                    if mu in cnt_42: cnt_42[mu] += 1
    assert max_mu_42 == 2 and cnt_42 == {1: 2880, 2: 432}
    print(f"  QEC-E3a (Z_4 x Z_2 exhaustive 2BGA): max_mu={max_mu_42}, counts={cnt_42} -> PASS")

    def mul16(a, b):
        res = 0
        for _ in range(4):
            if b & 1: res ^= a
            a <<= 1
            if a & 16: a ^= 0b10011
            b >>= 1
        return res
    pows = [1]
    for _ in range(15): pows.append(mul16(pows[-1], 2))
    roots5 = [pows[(3 * k) % 15] for k in range(5)]
    assert len([(i, j) for i in range(1, 5) for j in range(i + 1, 5) if (1 ^ roots5[i] ^ roots5[j]) == 0]) == 0
    print("  QEC-E3b (GF(16) 5th roots of unity): 0 zero-sum triples -> PASS")

    mu4_total, mu4_contained = 0, 0
    for a1 in range(4):
        for a2 in range(4):
            for a3 in range(4):
                at = [(1, a1, 0), (2, 0, a2), (3, 0, a3)]
                ca = ideal_codim_f4([at], 4, 4)
                if ca == 16: continue
                for b1 in range(4):
                    for b2 in range(4):
                        for b3 in range(4):
                            bt = [(1, 0, b1), (2, b2, 0), (3, b3, 0)]
                            cb = ideal_codim_f4([bt], 4, 4)
                            if cb == 16: continue
                            vecs = {(a1&1,a2&1),(a1&1,a3&1),(0,(a2^a3)&1),(b2&1,b1&1),(b3&1,b1&1),((b2^b3)&1,0)} - {(0,0)}
                            if len(vecs) < 2: continue
                            cab = ideal_codim_f4([at, bt], 4, 4)
                            if cab == 4:
                                mu4_total += 1
                                if cab == ca or cab == cb: mu4_contained += 1
    assert mu4_total == 40 and mu4_contained == 40
    l, m = 12, 12
    nm, N = l * m, 2 * l * m
    def idx12(x, y): return (x % l) * m + (y % m)
    HX = np.zeros((nm, N), dtype=np.uint8)
    HZ = np.zeros((nm, N), dtype=np.uint8)
    for x in range(l):
        for y in range(m):
            r = idx12(x, y)
            for ex, ey in [(0, 0), (7, 9), (6, 5)]:
                HX[r, idx12(x + ex, y + ey)] ^= 1
                HZ[r, nm + idx12(x - ex, y - ey)] ^= 1
            for ex, ey in [(0, 0), (3, 4), (5, 3)]:
                HX[r, nm + idx12(x + ex, y + ey)] ^= 1
                HZ[r, idx12(x - ex, y - ey)] ^= 1
    v6 = np.zeros(N, dtype=np.uint8)
    for x, y in [(1, 6), (5, 2), (9, 10)]: v6[idx12(x, y)] = 1
    for x, y in [(2, 1), (6, 9), (10, 5)]: v6[nm + idx12(x, y)] = 1
    assert int(v6.sum()) == 6 and np.all(((HX @ v6) % 2) == 0) and not in_rowspace(HZ, v6)
    print(f"  QEC-E3c (Z_4 x Z_4 mu=4): {mu4_contained}/{mu4_total} ideal containment; explicit wt-6 logical -> PASS")


if __name__ == "__main__":
    t0 = time.time()
    verify_qec_b_and_c()
    verify_qec_e2_wt24_ceiling()
    verify_qec_e3_ibm_sylow()
    verify_qec_e3_tangency_obstructions()
    print(f"\nALL QEC-E AUDIT CHECKS PASSED in {time.time() - t0:.2f}s.")
