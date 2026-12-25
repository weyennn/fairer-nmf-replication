"""Pemuat bersama: kode resmi Fairer-NMF (tidak diubah), cvxpy diganti modul kosong (hanya dipakai versi AM)."""
import os, sys, types
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.modules["cvxpy"] = types.ModuleType("cvxpy")
sys.path.insert(0, str(R / "kode_resmi"))
import matplotlib; matplotlib.use("Agg")
import nltk; nltk.data.path.insert(0, str(R / "data" / "nltk_data"))
import sklearn.datasets
_f = sklearn.datasets.fetch_20newsgroups
sklearn.datasets.fetch_20newsgroups = lambda **k: _f(data_home=str(R / "data" / "sklearn_data"), **k)
import fairnmf, utils


def muat(nama):
    lama = os.getcwd(); os.chdir(R / "data")   # utils.py membaca processed.cleveland.data dari folder kerja
    try:
        return utils.load_dataset(nama)
    finally:
        os.chdir(lama)
