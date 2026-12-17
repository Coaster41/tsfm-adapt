"""CPU tests for tsfm_adapt.data.build.physio: EDF/EDF+ round-trip, chunk selection determinism."""

import datetime as dt

import numpy as np

from tsfm_adapt.data.build.physio import (pick_chunks, read_edf_annotations, read_edf_header,
                                          read_edf_signal)


def _write_edf(path, start, rec_dur, signals, annotations=None):
    """signals: list of (label, dim, pmin, pmax, dmin, dmax, digital int16 array, n_per_rec).
    annotations: list of (onset, duration, text) -> one EDF Annotations signal (EDF+C)."""
    sigs = list(signals)
    n_rec = len(sigs[0][6]) // sigs[0][7]
    if annotations is not None:
        tals = [f"+{r * rec_dur:g}\x14\x14\x00".encode() for r in range(n_rec)]  # time-keeping TALs
        for i, (o, d, t) in enumerate(annotations):
            tals[i % n_rec] += f"+{o:g}\x15{d:g}\x14{t}\x14\x00".encode()
        nb = max(len(t) for t in tals) + 1
        nb += nb % 2
        blob = b"".join(t.ljust(nb, b"\x00") for t in tals)
        sigs.append(("EDF Annotations", "", -1, 1, -32768, 32767, np.frombuffer(blob, "<i2"), nb // 2))
    ns = len(sigs)

    def f(v, w):
        s = str(v).ljust(w)
        assert len(s) == w, (v, w)
        return s

    h = (f("0", 8) + f("X X X X", 80) + f("Startdate X X X X", 80) + start.strftime("%d.%m.%y")
         + start.strftime("%H.%M.%S") + f(256 * (ns + 1), 8)
         + f("EDF+C" if annotations is not None else "", 44) + f(n_rec, 8) + f(rec_dur, 8) + f(ns, 4))
    h += "".join(f(s[0], 16) for s in sigs) + "".join(f("", 80) for _ in sigs)
    h += "".join(f(s[1], 8) for s in sigs)
    for j in (2, 3, 4, 5):
        h += "".join(f(s[j], 8) for s in sigs)
    h += "".join(f("", 80) for _ in sigs) + "".join(f(s[7], 8) for s in sigs) + "".join(f("", 32) for _ in sigs)
    recs = np.concatenate([np.asarray(s[6], "<i2").reshape(n_rec, s[7]) for s in sigs], axis=1)
    path.write_bytes(h.encode("latin-1") + recs.tobytes())


def test_edf_roundtrip(tmp_path):
    g = np.random.default_rng(0)
    start = dt.datetime(1989, 4, 24, 16, 13, 0)
    d1 = g.integers(-2048, 2048, size=5 * 100).astype(np.int16)
    d2 = g.integers(-32768, 32767, size=5 * 1).astype(np.int16)
    sigs = [("EEG Fpz-Cz", "uV", -192.0, 192.0, -2048, 2047, d1, 100), ("Temp", "C", 30, 40, -32768, 32767, d2, 1)]
    ann = [(0, 30, "Sleep stage W"), (30, 60, "Sleep stage 1"), (90, 30, "Movement time")]
    p = tmp_path / "x.edf"
    _write_edf(p, start, 1, sigs, ann)
    hdr = read_edf_header(p)
    assert hdr.start == start and hdr.n_records == 5 and hdr.reserved == "EDF+C"
    assert [s.label for s in hdr.signals] == ["EEG Fpz-Cz", "Temp", "EDF Annotations"]
    x, fs = read_edf_signal(p, "EEG Fpz-Cz", hdr)
    assert fs == 100 and x.shape == (500,)
    np.testing.assert_allclose(x, (d1.astype(float) + 2048) * 384 / 4095 - 192, rtol=0, atol=1e-9)
    t, fs = read_edf_signal(p, "Temp")
    assert fs == 1
    np.testing.assert_allclose(t, (d2.astype(float) + 32768) * 10 / 65535 + 30, atol=1e-9)
    assert read_edf_annotations(p) == [(0.0, 30.0, "Sleep stage W"), (30.0, 60.0, "Sleep stage 1"),
                                       (90.0, 30.0, "Movement time")]


def test_pick_chunks_deterministic():
    a = pick_chunks(100, "sleep_edf|chunks|SC4001")
    b = pick_chunks(100, "sleep_edf|chunks|SC4001")
    c = pick_chunks(100, "sleep_edf|chunks|SC4002")
    assert len(a) == 48 and len(set(a.tolist())) == 48 and (np.diff(a) > 0).all()
    assert (a == b).all() and not (a == c).all()
    assert (pick_chunks(30, "k") == np.arange(30)).all()


def test_main_sleep_bout():
    from tsfm_adapt.data.build.physio import main_sleep_bout
    W, S = "Sleep stage W", "Sleep stage 2"
    ann = [(0, 600, W), (600, 1800, S), (2400, 3000, W), (5400, 1200, W), (6600, 30000, S),
           (36600, 1800, W), (38400, 600, "Sleep stage R"), (39000, 9000, W)]
    # W run 2400..6600 (70 min, two adjacent annotations) splits; 30 min run does not
    assert main_sleep_bout(ann) == (6600, 39000)
    assert main_sleep_bout(ann, max_wake_s=5000) == (600, 39000)
    assert main_sleep_bout([(0, 30, W)]) is None
