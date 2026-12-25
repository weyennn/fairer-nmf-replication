"""Tahap A: unduh kode resmi (commit tetap), hasil penulis, dan data; periksa SHA-256."""
import hashlib, io, urllib.request, zipfile
from pathlib import Path
import nltk
from sklearn.datasets import fetch_20newsgroups

R = Path(__file__).resolve().parents[1]
B = "https://raw.githubusercontent.com/ErinGeorge/Fairer-NMF/d635e37329359b35c8addffce8f81a03f7f14d69/"


def ambil(url):
    with urllib.request.urlopen(url, timeout=120) as h:
        return h.read()


def simpan(p, isi):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(isi)


for f in ("fairnmf.py", "utils.py", "experiments.ipynb", "LICENSE", "README.md"):
    simpan(R / "kode_resmi" / f, ambil(B + f))
for d in ("20n", "hd", "ortho1", "ortho2"):
    for s in ("s_losses", "s_errors", "s_grperr", "f_losses_MU", "f_errors_MU", "f_times_MU"):
        simpan(R / "data" / "hasil_penulis" / f"{d}_{s}.npy", ambil(B + f"data/{d}_{s}.npy"))
z = zipfile.ZipFile(io.BytesIO(ambil("https://archive.ics.uci.edu/static/public/45/heart+disease.zip")))
for f in ("processed.cleveland.data", "heart-disease.names"):
    simpan(R / "data" / f, z.read(f))
NLTK = R / "data" / "nltk_data"
NLTK.mkdir(parents=True, exist_ok=True)
nltk.data.path.insert(0, str(NLTK))   # NLTK menolak menulis di luar folder data yang terdaftar
if not nltk.download("stopwords", download_dir=str(NLTK), quiet=True):
    raise SystemExit("stopword NLTK gagal diunduh")
fetch_20newsgroups(data_home=str(R / "data" / "sklearn_data"), shuffle=True, random_state=1,
                   remove=("headers", "footers", "quotes"))
beda = []
for baris in (R / "SHA256SUMS").read_text().splitlines():
    h, f = baris.split(None, 1)
    if hashlib.sha256((R / f).read_bytes()).hexdigest() != h:
        beda.append(f)
if beda:
    raise SystemExit(f"SHA-256 berbeda dari yang dipakai di laptop: {beda}")
print("unduhan lengkap dan sama")
