"""Tahap B: ukuran kelompok dan uji rank 1 terhadap hasil penulis."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from umum import R, fairnmf, muat

for d in ("ortho1", "ortho2", "hd", "20n"):
    data = muat(d); Xs = data["Xs"]; X = np.concatenate(Xs)
    fairnmf.rng = np.random.default_rng(0)
    W, H, e = fairnmf.NMF(X, 1, max_iter=None, rel_tol=1e-4)
    Wh = W @ H
    gal = np.array([100 * np.linalg.norm(X[i] - Wh[i]) / np.linalg.norm(X[i]) for i in data["indices"]])
    ref = np.load(R / "data" / "hasil_penulis" / f"{d}_s_errors.npy")[:, 0, :]
    print(d, "ukuran", [len(x) for x in Xs], "fitur", X.shape[1])
    print("   galat rank1 kita   ", gal.round(5))
    print("   galat rank1 penulis", ref.mean(1).round(5), "sd", ref.std(1).max().round(6))
    print("   selisih maks (poin)", float(np.abs(gal - ref.mean(1)).max()))
