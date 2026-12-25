#!/usr/bin/env bash
# Replikasi Fairer NMF (MU) tahap A-E. Aman diulang: run yang sudah selesai dilewati.
# Pemakaian: ./run.sh [proses_paralel]   (bawaan 4, tiap proses 1 thread)
set -euo pipefail
cd "$(dirname "$0")"
J=${1:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip -q install -r requirements.txt
PY=".venv/bin/python -I -W ignore"
mkdir -p keluaran
.venv/bin/pip freeze > keluaran/pip_freeze.txt
$PY skrip/unduh.py
$PY skrip/cek_data.py | tee keluaran/cek_data.txt
seq 0 9 | xargs -P "$J" -I{} sh -c 'nice -n 10 .venv/bin/python -I -W ignore skrip/jalankan.py {} $(({}+1))' 2>&1 | tee keluaran/jalankan.log
$PY skrip/cocokkan.py | tee keluaran/cocokkan.txt
$PY skrip/uji_setara.py | tee keluaran/uji_setara.txt
tar czf hasil_replikasi.tar.gz keluaran
echo "SELESAI: $(pwd)/hasil_replikasi.tar.gz"
