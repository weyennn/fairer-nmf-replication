"""Tahap C: eksperimen penulis (exp_standard_NMF dan exp_Fairer_NMF 'mu', tol 1e-4) per data, ulangan, rank.

Satu berkas per (data, metode, rank, ulangan) sehingga aman dihentikan dan dilanjutkan. Kode resmi tidak diubah;
yang ditambahkan hanya seed (ditetapkan dari luar) dan batas waktu per run.
Pemakaian: python -I jalankan.py <ulangan_awal> <ulangan_akhir> [data ...]
"""
import os, signal, sys, time, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from umum import R, fairnmf, utils, muat

OUT = R / "keluaran" / "run"; OUT.mkdir(parents=True, exist_ok=True)
BATAS = 1800   # detik per run
os.environ["TQDM_DISABLE"] = "1"
utils.tqdm = lambda it, **k: it


class Habis(Exception):
    pass


def alarm(*a):
    raise Habis


signal.signal(signal.SIGALRM, alarm)
a, b = int(sys.argv[1]), int(sys.argv[2])
for d in sys.argv[3:] or ["ortho1", "ortho2", "hd", "20n"]:
    data = muat(d)
    for t in range(a, b):
        for r in data["ranks"]:
            for m in ("s", "f"):
                f = OUT / f"{d}_{m}_r{r}_t{t}.npz"
                if f.exists():
                    continue
                fairnmf.rng = np.random.default_rng([zlib.crc32(d.encode()), r, t, ord(m)])
                satu = dict(data, ranks=[r]); t0 = time.time(); signal.alarm(BATAS)
                try:
                    if m == "s":
                        L, E, G = utils.exp_standard_NMF(satu, num_trials=1)
                        isi = dict(losses=L[:, 0, 0], errors=E[:, 0, 0], grperr=G[:, 0, 0])
                    else:
                        L, E, _ = utils.exp_Fairer_NMF(satu, "mu", num_trials=1)
                        isi = dict(losses=L[:, 0, 0], errors=E[:, 0, 0])
                except Habis:
                    print(f"BATAS WAKTU {d} {m} r{r} t{t}", flush=True); continue
                finally:
                    signal.alarm(0)
                np.savez(f, detik=time.time() - t0, **isi)
        print(f"selesai {d} ulangan {t}", flush=True)
