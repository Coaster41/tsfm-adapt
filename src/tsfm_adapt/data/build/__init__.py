"""Dataset builders: raw sources -> processed/<id>/ and frozen/<id>/ (docs/CONTRACTS.md §2).

Owned by the ``data`` worktree.

- ``records``   :class:`SeriesRec`, the one record type every source reader yields
- ``registry``  one :class:`DatasetSpec` per study dataset (id, display name, freq, H, reader, ...)
- ``sources``   readers for the HF/arrow sources (GIFT-Eval, TIME, GIFT-Eval-Pretrain, BOOM), FreshRetailNet, pilot npz
- ``physio``    readers for MIT-BIH, Sleep-EDF, PPG-DaLiA and Tennessee Eastman
- ``tables``    splits, pool, C, draws, unseen split, test sample, valsub/sigval, halves (pure numpy/pandas)
- ``write``     processed + frozen files and manifests
"""
