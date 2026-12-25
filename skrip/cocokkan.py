"""Tahap D: hasil kita lawan .npy penulis, dengan kriteria yang ditetapkan di RENCANA.md sebelum hasil ada.

Cocok statistik: |selisih rata-rata| <= 3 * sqrt((s1^2 + s2^2) / 10). Cocok praktis: <= 1 poin (galat) atau 0,01 (kerugian).
Replikasi angka per data: >= 95% sel memenuhi salah satunya.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1]
RUN, REF = R / "keluaran" / "run", R / "data" / "hasil_penulis"
DATA = {"ortho1": (["rank rendah", "rank tinggi"], 9), "ortho2": (["1", "2", "3"], 6),
        "hd": (["sex=1", "sex=0"], 10), "20n": (["Computer", "Sale", "Recreation", "Politics", "Religion", "Science"], 20)}
UKUR = [("s", "errors", "s_errors", 1.0), ("s", "grperr", "s_grperr", 1.0), ("s", "losses", "s_losses", 0.01),
        ("f", "errors", "f_errors_MU", 1.0), ("f", "losses", "f_losses_MU", 0.01)]

baris, kurang = [], []
for d, (nama, nr) in DATA.items():
    for m, kunci, ref, praktis in UKUR:
        a = np.load(REF / f"{d}_{ref}.npy")          # kelompok x rank x ulangan
        k = np.full(a.shape, np.nan)
        for r in range(1, nr + 1):
            for t in range(10):
                f = RUN / f"{d}_{m}_r{r}_t{t}.npz"
                if f.exists():
                    k[:, r - 1, t] = np.load(f)[kunci]
                elif kunci != "grperr":
                    kurang.append(f.name)
        n = (~np.isnan(k)).sum(2)
        for i, g in enumerate(nama):
            for r in range(nr):
                if n[i, r] == 0:
                    continue
                x, y = k[i, r][~np.isnan(k[i, r])], a[i, r]
                sel = x.mean() - y.mean()
                batas = 3 * np.sqrt(x.std() ** 2 / len(x) + y.std() ** 2 / len(y))
                baris.append(dict(data=d, ukuran=ref, kelompok=g, rank=r + 1, n=len(x), kita=x.mean(), sd_kita=x.std(),
                                  penulis=y.mean(), sd_penulis=y.std(), selisih=sel,
                                  statistik=abs(sel) <= batas + 1e-12, praktis=abs(sel) <= praktis))
T = pd.DataFrame(baris); T["cocok"] = T.statistik | T.praktis
T.to_csv(R / "keluaran" / "perbandingan.csv", index=False)
print("run yang tidak ada:", len(set(kurang)), sorted(set(kurang))[:10])
g = T.groupby("data", sort=False)
print(pd.DataFrame({"sel": g.size(), "statistik": g.statistik.mean(), "praktis": g.praktis.mean(), "cocok": g.cocok.mean(),
                    "selisih_maks": g.selisih.apply(lambda s: s.abs().max())}).round(4))
print("\nper data x ukuran (proporsi cocok):"); print(T.pivot_table(index="data", columns="ukuran", values="cocok").round(3))
print("\nsel tidak cocok (selisih terbesar):")
print(T[~T.cocok].assign(a=lambda z: z.selisih.abs()).sort_values("a", ascending=False).head(15)
      [["data", "ukuran", "kelompok", "rank", "kita", "penulis", "sd_penulis", "selisih"]].round(4).to_string(index=False))
print("\npada rank tertinggi:")
for d, (_, nr) in DATA.items():
    z = T[(T.data == d) & (T["rank"] == nr)]
    print("==", d); print(z.pivot(index="kelompok", columns="ukuran", values="kita").round(4).to_string())

# grafik padanan Gambar 16-19 (20 Newsgroups): garis penuh = kita, putus-putus = penulis
fig, ax = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for j, (ref, judul) in enumerate([("s_errors", "Galat NMF standar (%)"), ("f_errors_MU", "Galat Fairer MU (%)"),
                                  ("s_losses", "Kerugian NMF standar"), ("f_losses_MU", "Kerugian Fairer MU")]):
    p = ax.flat[j]
    for i, gname in enumerate(DATA["20n"][0]):
        z = T[(T.data == "20n") & (T.ukuran == ref) & (T.kelompok == gname)]
        p.plot(z["rank"], z.kita, color=f"C{i}", label=gname)
        p.plot(z["rank"], z.penulis, color=f"C{i}", ls="--", lw=2.5, alpha=0.5)
    p.set_title(judul); p.set_xlabel("rank")
for a_, b_ in ((ax[0, 0], ax[0, 1]), (ax[1, 0], ax[1, 1])):
    lim = (min(a_.get_ylim()[0], b_.get_ylim()[0]), max(a_.get_ylim()[1], b_.get_ylim()[1])); a_.set_ylim(lim); b_.set_ylim(lim)
ax[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(R / "keluaran" / "gambar_20n.png", dpi=150)
