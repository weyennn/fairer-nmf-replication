# Fairer NMF replication (MU)

Re-runs the standard NMF and multiplicative-update Fairer NMF experiments of Kassab et al., "Towards a Fairer
Non-negative Matrix Factorization" (arXiv:2411.09847), and compares them with the authors' saved results.
The official code (https://github.com/ErinGeorge/Fairer-NMF, MIT) and the public datasets are downloaded at run time.
`ours/fairer_nmf.py` is a sparse-matrix implementation derived from that code (MIT, see THIRD_PARTY_NOTICES.md).
The alternating-minimization variant is not run.

    ./run.sh        # 4 single-threaded processes; safe to re-run, finished runs are skipped
