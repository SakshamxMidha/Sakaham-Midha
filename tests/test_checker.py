"""Tests for checker.py.

Two kinds of test:

* unit tests for the pieces that do the actual reasoning (the robust
  breakpoint search, the change-onset estimator, interval grouping, the NMEA
  checksum); and
* end-to-end tests that build a *synthetic* data pack in a temporary directory,
  inject one known fault, run the checker on it and assert that the fault is
  found and that nothing else is. These are the tests that show the checker
  generalises: the synthetic network has different station ids, a different
  number of stations, a different six weeks and a different logging interval
  from the pack it was developed against.

The supplied data pack is never read or modified by these tests.

Run with:   python -m pytest tests/ -q
        or: python tests/test_checker.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import checker as C   # noqa: E402


# --------------------------------------------------------------------------- #
# Synthetic data pack
# --------------------------------------------------------------------------- #

STATIONS = ["N1", "N2", "N3", "N4", "N5"]
START = pd.Timestamp("2024-06-01 00:00")
DAYS = 21
INTERVAL = 15          # deliberately not the 10 minutes of the supplied pack


def _nmea(sentence_body: str) -> str:
    c = 0
    for ch in sentence_body:
        c ^= ord(ch)
    return f"${sentence_body}*{c:02X}"


def _to_dm(deg: float, is_lat: bool) -> tuple:
    hemi = ("N" if deg >= 0 else "S") if is_lat else ("E" if deg >= 0 else "W")
    a = abs(deg)
    d = int(a)
    m = (a - d) * 60
    return f"{d:02d}{m:07.4f}" if is_lat else f"{d:03d}{m:07.4f}", hemi


def make_pack(path: str, seed: int = 7) -> dict:
    """Write a small, internally consistent synthetic network to `path`."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(path, "data"), exist_ok=True)
    os.makedirs(os.path.join(path, "gps"), exist_ok=True)

    idx = pd.date_range(START, periods=int(DAYS * 24 * 60 / INTERVAL), freq=f"{INTERVAL}min")
    hour = idx.hour + idx.minute / 60.0
    # a shared "weather" signal so the stations are genuinely comparable
    diurnal = 9 * np.sin((hour - 9) / 24 * 2 * np.pi)
    synoptic = pd.Series(rng.normal(0, 1, len(idx))).rolling(
        96, min_periods=1).mean().to_numpy() * 7
    ghi = np.clip(850 * np.sin((hour - 6) / 12 * np.pi), 0, None)
    ghi = ghi * (0.55 + 0.45 * pd.Series(rng.normal(0, 1, len(idx))).rolling(
        48, min_periods=1).mean().to_numpy().clip(-1, 1) * 0.5 + 0.2)
    ghi = np.clip(ghi, 0, 1200)

    meta = []
    for k, sid in enumerate(STATIONS):
        lat = 45.0 + 0.1 * k
        lon = -110.0 - 0.1 * k
        elev = 500 + 120 * k
        meta.append(dict(station_id=sid, name=f"Synthetic {sid}", lat=round(lat, 4),
                         lon=round(lon, 4), elevation_m=elev,
                         installed="2023-01-01", logger_interval_min=INTERVAL))
        temp = 14 - 0.0065 * elev + diurnal + synoptic + rng.normal(0, 0.35, len(idx))
        rh = np.clip(62 - 1.6 * (temp - np.mean(temp)) + rng.normal(0, 4, len(idx)), 4, 100)
        pres = 1013 * np.exp(-elev / 8400.0) + rng.normal(0, 0.4, len(idx)) + synoptic * 0.25
        wind = np.clip(9 + 4 * rng.normal(0, 1, len(idx)) + 0.3 * k, 0, None)
        wdir = (180 + 40 * rng.normal(0, 1, len(idx))) % 360
        rain = np.where(rng.random(len(idx)) < 0.01, rng.choice([0.2, 0.4, 0.6], len(idx)), 0.0)
        df = pd.DataFrame({
            "timestamp_utc": idx.strftime("%Y-%m-%d %H:%M"),
            "temp_c": np.round(temp, 1), "rh_pct": np.round(rh, 0),
            "pressure_hpa": np.round(pres, 1), "wind_kmh": np.round(wind, 1),
            "wind_dir_deg": np.round(wdir, 0).astype(int), "rain_mm": np.round(rain, 1),
            "ghi_wm2": np.round(ghi, 0).astype(int)})
        df.to_csv(os.path.join(path, "data", f"{sid}.csv"), index=False)

        lines = []
        for t in pd.date_range(START, idx[-1], freq="1h"):
            la, lah = _to_dm(lat + rng.normal(0, 2e-5), True)
            lo, loh = _to_dm(lon + rng.normal(0, 2e-5), False)
            body = (f"GPRMC,{t:%H%M%S}.00,A,{la},{lah},{lo},{loh},0.0,0.0,"
                    f"{t:%d%m%y},,,A")
            lines.append(f"{t:%Y-%m-%d %H:%M:%S},{_nmea(body)}")
        with open(os.path.join(path, "gps", f"{sid}.nmea"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    pd.DataFrame(meta).to_csv(os.path.join(path, "stations.csv"), index=False)
    with open(os.path.join(path, "maintenance_log.md"), "w") as fh:
        fh.write("# Synthetic log\n\n2024-06-10  N2  Looked at it, seemed fine.\n")
    return dict(index=idx, stations=list(STATIONS))


def run_checker(pack: str, out_dir: str) -> pd.DataFrame:
    out = os.path.join(out_dir, "flags.csv")
    rc = C.main([pack, "--out", out, "-q"])
    assert rc == 0, "checker returned non-zero"
    assert os.path.exists(out), "no flags.csv written"
    return pd.read_csv(out, keep_default_na=False)


@pytest.fixture()
def clean_pack(tmp_path):
    p = tmp_path / "pack"
    make_pack(str(p))
    return str(p)


def edit_csv(pack: str, sid: str, fn):
    path = os.path.join(pack, "data", f"{sid}.csv")
    df = pd.read_csv(path)
    df = fn(df)
    df.to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# Unit tests
# --------------------------------------------------------------------------- #

def test_mad_is_robust():
    x = np.concatenate([np.zeros(100), [1000.0]])
    assert C.mad(x) == pytest.approx(0.0, abs=1e-9)
    assert C.mad(np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == pytest.approx(1.4826, rel=1e-3)


def test_runs_of_equal():
    s = pd.Series([1, 1, 1, 2, 3, 3])
    assert list(C.runs_of_equal(s)) == [(0, 3, 1), (3, 1, 2), (4, 2, 3)]


def test_contiguous_groups_bridges_small_holes():
    step = pd.Timedelta("10min")
    idx = pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 00:10",
                            "2025-01-01 00:40",            # 2 samples missing
                            "2025-01-01 05:00"])           # far away
    assert len(C.contiguous_groups(idx, step, bridge=0)) == 3
    assert len(C.contiguous_groups(idx, step, bridge=6)) == 2


def test_breakpoint_finds_the_true_step_not_the_first_tie():
    """The regression this guards against: scoring on |difference of medians|
    alone saturates, so every cut after the real one ties and the earliest wins."""
    v = pd.Series([0.0] * 300 + [50.0] * 300,
                  index=pd.date_range("2025-01-01", periods=600, freq="1h"))
    pos, delta = C.single_breakpoint(v, min_len=24)
    assert pos == 300
    assert delta == pytest.approx(50.0)


def test_breakpoint_declines_on_flat_data():
    v = pd.Series(np.random.default_rng(0).normal(0, 1, 400),
                  index=pd.date_range("2025-01-01", periods=400, freq="1h"))
    pos, delta = C.single_breakpoint(v, min_len=48)
    assert abs(delta) < 0.6      # no real step to find


def test_cusum_finds_the_onset_of_a_ramp():
    """A breakpoint search lands late on a ramp; the CUSUM estimator should not."""
    idx = pd.date_range("2025-03-01", periods=40, freq="1D")
    v = pd.Series(np.concatenate([np.zeros(20), np.linspace(0.2, 5, 20)]), index=idx)
    onset = C.cusum_onset(v, upward=True)
    assert onset is not None
    assert abs((onset - idx[19]).days) <= 2


def test_nmea_checksum_and_degree_parsing(tmp_path):
    pack = tmp_path / "p"
    os.makedirs(pack / "gps")
    good = _nmea("GPRMC,120000.00,A,4500.0000,N,11000.0000,W,0.0,0.0,010624,,,A")
    bad = good[:-2] + "00"
    with open(pack / "gps" / "Z1.nmea", "w") as fh:
        fh.write(f"2024-06-01 12:00:00,{good}\n2024-06-01 13:00:00,{bad}\n")
    gps = C.load_gps(str(pack), "Z1")
    assert list(gps.cksum_ok) == [True, False]
    assert gps.lat.iloc[0] == pytest.approx(45.0)
    assert gps.lon.iloc[0] == pytest.approx(-110.0)


def test_load_gps_survives_garbage(tmp_path):
    pack = tmp_path / "p"
    os.makedirs(pack / "gps")
    with open(pack / "gps" / "Z1.nmea", "w") as fh:
        fh.write("not a sentence at all\n")
        fh.write("2024-06-01 12:00:00,$GPRMC,trunc\n")
        fh.write("\n")
        fh.write("2024-06-01 13:00:00," + _nmea(
            "GPRMC,130000.00,V,,,,,,,010624,,,N") + "\n")
    gps = C.load_gps(str(pack), "Z1")
    assert len(gps) == 2            # the blank and the prose line are skipped
    assert gps.status.iloc[-1] == "V"


def test_findings_only_emit_allowed_actions():
    for a in C.ACTIONS:
        C.Finding("X", "all", None, None, "i", a, "n").row()
    with pytest.raises(AssertionError):
        C.Finding("X", "all", None, None, "i", "delete", "n").row()


# --------------------------------------------------------------------------- #
# End-to-end: schema and the clean case
# --------------------------------------------------------------------------- #

def test_schema_and_formats(clean_pack, tmp_path):
    df = run_checker(clean_pack, str(tmp_path))
    assert list(df.columns) == C.COLUMNS
    assert set(df.action) <= set(C.ACTIONS)
    for col in ("start_utc", "end_utc"):
        for v in df[col]:
            if v != "":
                pd.Timestamp(v)
                assert len(v) == 16 and v[4] == "-" and v[10] == " "
    assert (df.note.str.len() > 20).all() or df.empty
    # every flag names a real station and a real channel
    assert set(df.station_id) <= set(STATIONS)
    assert set(df.channel) <= set(
        ["all", "metadata", "temp_c", "rh_pct", "pressure_hpa", "wind_kmh",
         "wind_dir_deg", "rain_mm", "ghi_wm2"])


def test_clean_pack_is_quiet(clean_pack, tmp_path):
    """False-positive guard: a healthy synthetic network should produce almost
    nothing. This is the test that fails first if a threshold is tightened too far."""
    df = run_checker(clean_pack, str(tmp_path))
    assert len(df) <= 2, f"too many flags on clean data:\n{df.to_string()}"


def test_output_goes_to_cwd_not_the_pack(clean_pack, tmp_path):
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    rc = subprocess.run([sys.executable,
                         os.path.join(os.path.dirname(os.path.dirname(
                             os.path.abspath(__file__))), "checker.py"),
                         clean_pack, "-q"],
                        cwd=out_dir, capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr
    assert (out_dir / "flags.csv").exists()
    assert not os.path.exists(os.path.join(clean_pack, "flags.csv"))


# --------------------------------------------------------------------------- #
# End-to-end: one injected fault at a time
# --------------------------------------------------------------------------- #

def test_detects_a_missing_interval(clean_pack, tmp_path):
    def cut(df):
        return pd.concat([df.iloc[:400], df.iloc[460:]], ignore_index=True)
    edit_csv(clean_pack, "N3", cut)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N3") & df.issue.str.contains("no records")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "exclude"
    assert "15.0 h" in hit.iloc[0].issue


def test_detects_a_stuck_sensor(clean_pack, tmp_path):
    def stick(df):
        df.loc[1000:1100, "temp_c"] = 7.7
        return df
    edit_csv(clean_pack, "N2", stick)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N2") & (df.channel == "temp_c")
             & df.issue.str.contains("stuck")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "exclude"
    assert "7.7" in hit.iloc[0].issue


def test_does_not_call_a_calm_spell_a_stuck_sensor(clean_pack, tmp_path):
    """Low variance is not a fault. A plausibly calm night of wind at the
    bucket's own resolution must not be flagged."""
    def calm(df):
        df.loc[2000:2120, "wind_kmh"] = 0.0
        return df
    edit_csv(clean_pack, "N4", calm)
    df = run_checker(clean_pack, str(tmp_path))
    assert df[(df.station_id == "N4") & (df.channel == "wind_kmh")].empty


def test_detects_a_physically_impossible_reading(clean_pack, tmp_path):
    def impossible(df):
        df.loc[500, "rh_pct"] = 140.0
        df.loc[900, "pressure_hpa"] = 3.0
        return df
    edit_csv(clean_pack, "N1", impossible)
    df = run_checker(clean_pack, str(tmp_path))
    rows = df[(df.station_id == "N1") & df.issue.str.contains("physically")]
    assert len(rows) >= 2
    assert set(rows.action) == {"exclude"}


def test_detects_a_duplicate_timestamp(clean_pack, tmp_path):
    def dup(df):
        return pd.concat([df, df.iloc[300:320]], ignore_index=True)
    edit_csv(clean_pack, "N5", dup)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N5") & df.issue.str.contains("repeated")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "correct"      # identical values: de-duplicate
    assert "identical" in hit.iloc[0].issue


def test_detects_conflicting_duplicate_timestamps(clean_pack, tmp_path):
    def dup(df):
        extra = df.iloc[300:320].copy()
        extra["temp_c"] = extra["temp_c"] + 5.0
        return pd.concat([df, extra], ignore_index=True)
    edit_csv(clean_pack, "N5", dup)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N5") & df.issue.str.contains("repeated")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "exclude"      # cannot choose between them


def test_handles_an_unexpected_station_id(clean_pack, tmp_path):
    """A station that is not in the metadata, and metadata for a station with no
    data. Neither may crash the run, and both should be reported."""
    import shutil
    shutil.copy(os.path.join(clean_pack, "data", "N1.csv"),
                os.path.join(clean_pack, "data", "ZZ99.csv"))
    sfile = os.path.join(clean_pack, "stations.csv")
    s = pd.read_csv(sfile)
    s.loc[len(s)] = dict(station_id="GHOST", name="Nowhere", lat=44.0, lon=-111.0,
                         elevation_m=100, installed="2020-01-01",
                         logger_interval_min=INTERVAL)
    s.to_csv(sfile, index=False)
    df = run_checker(clean_pack, str(tmp_path))
    assert (df.station_id == "ZZ99").any()
    assert df[(df.station_id == "ZZ99")].issue.str.contains("not listed").any()
    ghost = df[df.station_id == "GHOST"]
    assert len(ghost) == 1 and ghost.iloc[0].action == "exclude"


def test_detects_gps_checksum_corruption(clean_pack, tmp_path):
    path = os.path.join(clean_pack, "gps", "N2.nmea")
    lines = open(path).read().splitlines()
    for i in range(0, len(lines), 7):                 # corrupt ~14% of them
        lines[i] = lines[i][:-2] + "FF"
    open(path, "w").write("\n".join(lines) + "\n")
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N2") & df.issue.str.contains("checksum")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "keep"          # clock still recoverable
    assert hit.iloc[0].channel == "metadata"


def test_detects_a_clock_offset_against_gps(clean_pack, tmp_path):
    """Shift the logger's own timestamps on both the data and the GPS lines by
    three hours part-way through, leaving the GPS's UTC alone."""
    shift = pd.Timedelta("3h")
    dpath = os.path.join(clean_pack, "data", "N4.csv")
    df = pd.read_csv(dpath)
    ts = pd.to_datetime(df.timestamp_utc)
    half = len(df) // 2
    ts.iloc[half:] = ts.iloc[half:] - shift
    df.timestamp_utc = ts.dt.strftime("%Y-%m-%d %H:%M")
    df.to_csv(dpath, index=False)
    gpath = os.path.join(clean_pack, "gps", "N4.nmea")
    out = []
    cut = pd.to_datetime(pd.read_csv(dpath).timestamp_utc).iloc[half]
    for line in open(gpath).read().splitlines():
        stamp, sent = line.split(",", 1)
        t = pd.Timestamp(stamp)
        out.append(f"{t - shift if t >= cut else t:%Y-%m-%d %H:%M:%S},{sent}")
    open(gpath, "w").write("\n".join(out) + "\n")
    res = run_checker(clean_pack, str(tmp_path))
    hit = res[(res.station_id == "N4") & res.issue.str.contains("clock")]
    assert len(hit) >= 1
    assert "3.00 h" in hit.iloc[0].issue
    assert hit.iloc[0].action == "correct"


def test_detects_a_pressure_offset_step(clean_pack, tmp_path):
    def bump(df):
        df.loc[1200:, "pressure_hpa"] = df.loc[1200:, "pressure_hpa"] + 5.0
        return df
    edit_csv(clean_pack, "N3", bump)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N3") & (df.channel == "pressure_hpa")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "correct"
    assert "+5" in hit.iloc[0].issue


def test_detects_a_wind_scale_error(clean_pack, tmp_path):
    def scale(df):
        df.loc[1200:, "wind_kmh"] = (df.loc[1200:, "wind_kmh"] / 3.0).round(1)
        return df
    edit_csv(clean_pack, "N2", scale)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N2") & (df.channel == "wind_kmh")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "exclude"
    assert "low" in hit.iloc[0].issue


def test_detects_a_mislocated_station(clean_pack, tmp_path):
    sfile = os.path.join(clean_pack, "stations.csv")
    s = pd.read_csv(sfile)
    s.loc[s.station_id == "N5", "lat"] = s.loc[s.station_id == "N5", "lat"] - 0.3
    s.to_csv(sfile, index=False)
    df = run_checker(clean_pack, str(tmp_path))
    hit = df[(df.station_id == "N5") & (df.channel == "metadata")]
    assert len(hit) == 1
    assert hit.iloc[0].action == "correct"
    assert "latitude" in hit.iloc[0].note


def test_missing_gps_directory_is_not_fatal(clean_pack, tmp_path):
    import shutil
    shutil.rmtree(os.path.join(clean_pack, "gps"))
    df = run_checker(clean_pack, str(tmp_path))
    assert (df.channel == "metadata").any()
    assert df[df.issue.str.contains("no GPS file")].action.eq("keep").all()


def test_missing_metadata_is_not_fatal(clean_pack, tmp_path):
    os.remove(os.path.join(clean_pack, "stations.csv"))
    df = run_checker(clean_pack, str(tmp_path))
    assert list(df.columns) == C.COLUMNS       # ran to completion


def test_unreadable_station_file_is_reported_not_fatal(clean_pack, tmp_path):
    open(os.path.join(clean_pack, "data", "BAD.csv"), "w").write("")
    df = run_checker(clean_pack, str(tmp_path))
    bad = df[df.station_id == "BAD"]
    assert len(bad) == 1 and bad.iloc[0].action == "exclude"


def test_unparseable_timestamps_are_reported(clean_pack, tmp_path):
    def wreck(df):
        df.loc[700, "timestamp_utc"] = "not a date"
        return df
    edit_csv(clean_pack, "N1", wreck)
    df = run_checker(clean_pack, str(tmp_path))
    assert df[(df.station_id == "N1")
              & df.issue.str.contains("unreadable timestamp")].shape[0] == 1


def test_no_duplicate_flag_rows(clean_pack, tmp_path):
    def mess(df):
        df.loc[1000:1100, "temp_c"] = 7.7
        df.loc[500, "rh_pct"] = 140.0
        return df
    edit_csv(clean_pack, "N2", mess)
    df = run_checker(clean_pack, str(tmp_path))
    key = ["station_id", "channel", "start_utc", "end_utc", "issue"]
    assert not df.duplicated(subset=key).any()


def test_missing_data_pack_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit):
        C.run(str(tmp_path / "nope"), str(tmp_path / "flags.csv"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
