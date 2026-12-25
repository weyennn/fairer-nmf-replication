"""Tahap E: fairer_nmf.py (implementasi tesis) lawan kode resmi pada data asli paper, seed dan pengaturan sama."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy import sparse
from umum import R, fairnmf, muat
sys.path.insert(0, str(R / "ours"))
from fairer_nmf import fairer_nmf_mu

lolos = True
for d, ranks in (("hd", (5,)), ("20n", (5, 10, 20))):
    Xs = muat(d)["Xs"]
    for r in ranks:
        fairnmf.rng = np.random.default_rng(r)
        _, H1, e1, m1 = fairnmf.FairNMF_MU(Xs, r, max_iter=1000, rel_tol=1e-4)
        _, H2, e2, m2, it = fairer_nmf_mu([sparse.csr_matrix(X) for X in Xs], r, np.random.default_rng(r),
                                          max_iter=1000, rel_tol=1e-4)
        sama_it = e1.shape[1] == it
        dH = np.abs(H1 - H2).max(); de = np.abs(e1 - e2).max() if sama_it else np.inf; dm = np.abs(m1 - m2).max()
        ok = sama_it and max(dH, de, dm) < 1e-6; lolos &= bool(ok)
        print(f"{d} rank {r}: iterasi {e1.shape[1]} vs {it}; selisih H {dH:.1e}, galat {de:.1e}, E_l {dm:.1e} -> {'LOLOS' if ok else 'GAGAL'}")
print("SETARA" if lolos else "TIDAK SETARA")
