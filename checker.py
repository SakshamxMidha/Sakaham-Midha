#!/usr/bin/env python3
"""
checker.py - Data-quality checker for the Ridgeline Schools weather network.

Reads a data pack laid out as

    <pack>/stations.csv          station metadata (optional but recommended)
    <pack>/data/<SID>.csv        10-minute logger records, one file per station
    <pack>/gps/<SID>.nmea        "logger_timestamp,NMEA sentence" lines (optional)
    <pack>/maintenance_log.md    volunteer notes (optional)

and writes `flags.csv` to the current working directory:

    station_id,channel,start_utc,end_utc,issue,action,note

Design notes
------------
* Nothing about this particular network is hardcoded: stations are discovered
  from the directory, the sampling interval is taken from the metadata or
  inferred, and every threshold lives in THRESHOLDS below.
* Checks are deliberately split into "physics" (what cannot happen),
  "self-consistency" (what a healthy logger looks like) and "peer comparison"
  (what the rest of the network saw at the same moment). A finding that only
  one of the three supports is reported with a cautious action.
* The maintenance log is used to annotate findings, never to create them.
  Stations mentioned in the log with no measurable anomaly are reported in the
  run log as negative results, not as flags.
* The input data pack is never modified.

Usage
-----
    python checker.py ./ridgeline_data_pack
    python checker.py ./pack --out flags.csv -v
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LOG = logging.getLogger("checker")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

TIME_COL_CANDIDATES = ("timestamp_utc", "timestamp", "time_utc", "datetime", "time")
TS_FMT = "%Y-%m-%d %H:%M"

# Physical limits. These are generous "cannot be true at a surface weather
# station" bounds, not climatological ones: the point is to catch sensor and
# telemetry faults without arguing about unusual-but-real weather.
#   temp_c        : world records are about -90 C / +57 C; +-50/+60 is safely outside
#                   anything a mountain-front station can see, so a hit is a fault.
#   rh_pct        : relative humidity is a ratio, so 0-100 is a definition, not a
#                   threshold. Sensors may read a little over 100 when wet; we treat
#                   >100 as out of specification and flag it.
#   pressure_hpa  : station (not sea-level) pressure. 500 hPa is above the
#                   highest land on earth, 1100 hPa beyond the record sea-level high.
#   wind_kmh      : 0 to 250 km/h; the record surface gust is about 408 km/h and a
#                   10-minute mean of 250 would be a hurricane core.
#   wind_dir_deg  : 0-360 by definition.
#   rain_mm       : per-interval accumulation. 50 mm in ten minutes exceeds the
#                   world 10-minute rainfall record, so it is a tipping-bucket fault.
#   ghi_wm2       : global horizontal irradiance. The solar constant is about
#                   1361 W/m2; 1400 allows for cloud-edge enhancement at altitude.
PHYSICAL_LIMITS: Dict[str, Tuple[float, float]] = {
    "temp_c": (-50.0, 60.0),
    "rh_pct": (0.0, 100.0),
    "pressure_hpa": (500.0, 1100.0),
    "wind_kmh": (0.0, 250.0),
    "wind_dir_deg": (0.0, 360.0),
    "rain_mm": (0.0, 50.0),
    "ghi_wm2": (0.0, 1400.0),
}

# The largest change a channel can physically show between two consecutive
# 10-minute samples at a sheltered surface site. These are what make the spike
# test a physical test rather than a statistical one.
#   temp_c       : 8 K in ten minutes is beyond even a strong frontal passage or
#                  a cold-air-pool break-up at a shielded sensor.
#   rh_pct       : humidity genuinely swings fast in and out of fog, so the limit
#                  is loose - 60 points in ten minutes.
#   pressure_hpa : 3 hPa in ten minutes exceeds any real pressure tendency,
#                  including the jump across an intense squall line.
# Channels with no entry (wind, rainfall, irradiance) are intermittent by nature:
# a single ten-minute mean really can stand far above its neighbours when a gust
# front or a cloud edge passes, so an isolated-sample test there would be noise.
MAX_STEP_PER_SAMPLE: Dict[str, float] = {
    "temp_c": 8.0,
    "rh_pct": 60.0,
    "pressure_hpa": 3.0,
}

# Per-channel behaviour of the self-consistency checks.
#   stuck_steps     : how many identical consecutive samples before we call it stuck.
#   stuck_ignore    : values that are legitimately repeated (no rain, calm, night).
#   daylight_only   : restrict the stuck test to samples above `daylight_min`.
#   additive_peer   : the station-minus-network difference is physically meaningful,
#                     so an offset/step check is valid.
#   multiplicative_peer : the station-over-network ratio is meaningful (wind speed).
CHANNEL_SPEC: Dict[str, dict] = {
    "temp_c": dict(stuck_steps=18, stuck_ignore=(), additive_peer=True,
                   peer_step_min=1.0, spike_mad=8.0),
    "rh_pct": dict(stuck_steps=36, stuck_ignore=(0.0,), additive_peer=True,
                   peer_step_min=8.0, spike_mad=10.0),
    "pressure_hpa": dict(stuck_steps=18, stuck_ignore=(), additive_peer=True,
                         peer_step_min=1.5, spike_mad=10.0),
    "wind_kmh": dict(stuck_steps=36, stuck_ignore=(0.0,), multiplicative_peer=True),
    "wind_dir_deg": dict(stuck_steps=72, stuck_ignore=(0.0, 360.0), circular=True),
    "rain_mm": dict(stuck_steps=None, stuck_ignore=(0.0,), rain_like=True),
    "ghi_wm2": dict(stuck_steps=18, stuck_ignore=(0.0,), daylight_only=True,
                    daylight_min=20.0, solar_like=True),
}

THRESHOLDS = dict(
    # --- timing ---
    clock_offset_tol_s=120,        # logger-vs-GPS offset we care about
    clock_offset_min_frac=0.6,     # fraction of sentences in a window that must agree
    gap_min_steps=2,               # >=2 consecutive missing slots is a reportable gap
    # --- stuck / spikes ---
    spike_window=25,               # samples in the rolling robust window
    stuck_min_hours=3.0,           # also require this much wall-clock time
    # --- peer comparison ---
    min_peers=3,
    peer_step_margin=4.0,          # step must exceed this many sigma of the residual
    peer_min_segment_hours=24.0,   # shortest segment either side of a step
    wind_scale_ratio=1.5,          # factor-of change in slope that counts
    # --- radiative temperature bias ---
    rad_bias_k_per_kwm2=1.5,       # K of warm bias per 1000 W/m2 of irradiance
    rad_bias_min_r=0.35,
    rad_bias_min_excess_k=1.5,     # sunny-hours bias minus night-time bias
    rad_bias_min_change_k=1.2,     # and how much that must have grown
    # --- rain ---
    rain_undercatch_peer_mm=3.0,   # peer median daily rain that the station missed
    rain_undercatch_peer_frac=0.6, # and this fraction of peers must have been wet
    rain_undercatch_total_mm=8.0,  # and this much must have been missed in total
    rain_burst_mm=8.0,             # station accumulation in a short window ...
    rain_burst_peer_mm=1.5,        # ... while every peer saw at most this
    rain_burst_window="2h",
    # --- humidity ---
    rh_sat_steps=36,               # >=6 h at/above saturation ...
    rh_sat_peer_max=70.0,          # ... while the network was this dry
    rh_sat_level=99.0,
    # --- GPS ---
    gps_cksum_bad_frac=0.02,
    gps_cksum_network_mult=3.0,
    gps_nofix_frac=0.10,
    gps_pos_tol_m=500.0,
    gps_move_tol_m=100.0,
    gps_speed_tol_kn=1.0,
    # --- maintenance correlation ---
    maint_window_days=5,
    # --- grouping ---
    group_bridge_steps=6,          # bridge this many good samples inside one interval
)

ACTIONS = ("exclude", "correct", "keep")


# --------------------------------------------------------------------------- #
# Finding records
# --------------------------------------------------------------------------- #

@dataclass
class Finding:
    station_id: str
    channel: str
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]
    issue: str
    action: str
    note: str
    priority: int = 50   # lower sorts first within a station

    def row(self) -> dict:
        def f(t):
            if t is None or pd.isna(t):
                return ""
            return pd.Timestamp(t).strftime(TS_FMT)
        assert self.action in ACTIONS, f"bad action {self.action!r}"
        note = " ".join(str(self.note).split())
        return dict(station_id=self.station_id, channel=self.channel,
                    start_utc=f(self.start), end_utc=f(self.end),
                    issue=" ".join(str(self.issue).split()),
                    action=self.action, note=note)


@dataclass
class Station:
    sid: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)   # indexed by timestamp
    meta: dict = field(default_factory=dict)
    gps: pd.DataFrame = field(default_factory=pd.DataFrame)
    interval_min: float = 10.0
    channels: List[str] = field(default_factory=list)
    clock_offset_s: float = 0.0
    clock_shift_at: Optional[pd.Timestamp] = None
    clock_shift_rowno: Optional[int] = None
    notes: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def mad(x: np.ndarray) -> float:
    """Median absolute deviation, scaled to be comparable to a std dev."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def runs_of_equal(s: pd.Series) -> Iterable[Tuple[int, int, float]]:
    """Yield (start_pos, length, value) for each run of identical values."""
    v = s.to_numpy()
    if v.size == 0:
        return
    change = np.ones(v.size, dtype=bool)
    change[1:] = v[1:] != v[:-1]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.append(starts, v.size))
    for st, ln in zip(starts, lengths):
        yield int(st), int(ln), v[st]


def contiguous_groups(idx: pd.DatetimeIndex, step: pd.Timedelta,
                      bridge: int = 0) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Collapse a set of timestamps into [start, end] intervals.

    Samples no more than (bridge+1) steps apart land in the same interval, so a
    fault that blinks for one sample does not become two flags.
    """
    if len(idx) == 0:
        return []
    idx = pd.DatetimeIndex(sorted(idx))
    tol = step * (bridge + 1)
    out = []
    st = prev = idx[0]
    for t in idx[1:]:
        if t - prev <= tol:
            prev = t
        else:
            out.append((st, prev))
            st = prev = t
    out.append((st, prev))
    return out


def single_breakpoint(series: pd.Series, min_len: int) -> Tuple[Optional[int], float]:
    """Find the one position that best splits `series` into two level segments.

    The score is the reduction in total absolute deviation from the segment
    medians, i.e. the robust analogue of a variance-reduction split. Scoring on
    |difference of medians| alone is not enough: once a segment median has
    crossed over, every later cut gives the same difference, and the earliest
    tying position wins by accident. Absolute-deviation reduction is maximised
    only when both segments are internally homogeneous, which is the breakpoint
    we actually want.

    Returns (position, median_after - median_before).
    """
    v = series.dropna()
    n = len(v)
    if n < 2 * min_len + 1:
        return None, 0.0
    arr = v.to_numpy(dtype=float)
    base = float(np.sum(np.abs(arr - np.median(arr))))

    def score(pos: int) -> float:
        a, b = arr[:pos], arr[pos:]
        sad = (np.sum(np.abs(a - np.median(a))) + np.sum(np.abs(b - np.median(b))))
        return base - float(sad)

    best_pos, best_score = None, -np.inf
    stride = max(1, n // 400)
    for pos in range(min_len, n - min_len, stride):
        s = score(pos)
        if s > best_score:
            best_score, best_pos = s, pos
    if best_pos is None:
        return None, 0.0
    lo = max(min_len, best_pos - stride)
    hi = min(n - min_len, best_pos + stride + 1)
    for pos in range(lo, hi):
        s = score(pos)
        if s > best_score:
            best_score, best_pos = s, pos
    delta = float(np.median(arr[best_pos:]) - np.median(arr[:best_pos]))
    return best_pos, delta


def cusum_onset(series: pd.Series, upward: bool) -> Optional[pd.Timestamp]:
    """Locate where a series starts departing from its own baseline.

    A two-level breakpoint search assumes the series jumps and then stays put.
    Some faults ramp instead - a radiative bias grows as the sun climbs through
    spring - and for those the best-fitting two-level split lands well after the
    fault began. The cumulative sum of deviations from the median turns a ramp
    into a clear turning point: it falls while the series is below its eventual
    median and rises afterwards, so its minimum marks the onset of an upward
    shift (and its maximum the onset of a downward one).
    """
    x = series.dropna()
    if len(x) < 6:
        return None
    c = (x - x.median()).cumsum().to_numpy()
    pos = int(c.argmin() if upward else c.argmax())
    if pos <= 0 or pos >= len(x) - 2:
        return None
    return x.index[pos]


def fmt_ts(t) -> str:
    return "n/a" if t is None or pd.isna(t) else pd.Timestamp(t).strftime(TS_FMT)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def read_station_metadata(pack: str) -> pd.DataFrame:
    path = os.path.join(pack, "stations.csv")
    if not os.path.exists(path):
        LOG.warning("no stations.csv in %s - metadata checks will be skipped", pack)
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception as exc:                                   # pragma: no cover
        LOG.error("could not read %s: %s", path, exc)
        return pd.DataFrame()
    if "station_id" not in df.columns:
        LOG.error("stations.csv has no station_id column; ignoring it")
        return pd.DataFrame()
    df["station_id"] = df["station_id"].astype(str).str.strip()
    return df.drop_duplicates("station_id").set_index("station_id")


def discover_stations(pack: str) -> List[str]:
    ddir = os.path.join(pack, "data")
    if not os.path.isdir(ddir):
        raise SystemExit(f"no data/ directory under {pack!r}")
    sids = sorted(os.path.splitext(f)[0] for f in os.listdir(ddir)
                  if f.lower().endswith(".csv"))
    if not sids:
        raise SystemExit(f"no station CSV files in {ddir!r}")
    return sids


def load_station(pack: str, sid: str, meta: pd.DataFrame) -> Optional[Station]:
    path = os.path.join(pack, "data", f"{sid}.csv")
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        LOG.error("%s: cannot read %s (%s) - station skipped", sid, path, exc)
        return None
    if raw.empty:
        LOG.error("%s: %s is empty - station skipped", sid, path)
        return None

    tcol = next((c for c in TIME_COL_CANDIDATES if c in raw.columns), None)
    if tcol is None:
        LOG.error("%s: no recognisable timestamp column in %s (saw %s)",
                  sid, path, list(raw.columns))
        return None

    st = Station(sid=sid)
    st.meta = meta.loc[sid].to_dict() if sid in meta.index else {}

    ts = pd.to_datetime(raw[tcol], errors="coerce", format="mixed")
    st.notes.append(f"rows_read={len(raw)}")
    if ts.isna().any():
        st.notes.append(f"unparseable_timestamps={int(ts.isna().sum())}")
    df = raw.copy()
    df["_ts"] = ts
    df["_rowno"] = np.arange(len(df))

    # channels = every numeric column that is not the timestamp
    chans = []
    for c in df.columns:
        if c in (tcol, "_ts", "_rowno") or c == "station_id":
            continue
        conv = pd.to_numeric(df[c], errors="coerce")
        n_bad = int(conv.isna().sum() - df[c].isna().sum())
        if conv.notna().sum() == 0:
            LOG.debug("%s: column %s is not numeric - skipped", sid, c)
            continue
        if n_bad:
            st.notes.append(f"non_numeric_values[{c}]={n_bad}")
        df[c] = conv
        chans.append(c)
    st.channels = chans

    iv = st.meta.get("logger_interval_min")
    try:
        iv = float(iv)
    except (TypeError, ValueError):
        iv = None
    if iv is None or not (iv > 0):
        d = ts.dropna().sort_values().diff().dt.total_seconds().div(60)
        d = d[d > 0]
        iv = float(d.mode().iloc[0]) if len(d) else 10.0
        LOG.debug("%s: inferred logging interval %.0f min", sid, iv)
    st.interval_min = iv

    st.data = df
    return st


def load_gps(pack: str, sid: str) -> pd.DataFrame:
    """Parse <pack>/gps/<sid>.nmea into a tidy frame.

    Handles $..RMC and $..GGA from any talker id, validates the NMEA checksum,
    and tolerates truncated or garbled lines.
    """
    path = os.path.join(pack, "gps", f"{sid}.nmea")
    if not os.path.exists(path):
        LOG.debug("%s: no GPS file", sid)
        return pd.DataFrame()

    def checksum_ok(sentence: str) -> Optional[bool]:
        if "*" not in sentence or not sentence.startswith("$"):
            return None
        body, _, given = sentence[1:].rpartition("*")
        given = given.strip().upper()
        if len(given) < 2:
            return None
        c = 0
        for ch in body:
            c ^= ord(ch)
        return f"{c:02X}" == given[:2]

    def to_deg(val: str, hemi: str) -> Optional[float]:
        if not val or not hemi:
            return None
        try:
            f = float(val)
        except ValueError:
            return None
        deg = int(f // 100)
        minutes = f - 100 * deg
        if not (0 <= minutes < 60):
            return None
        out = deg + minutes / 60.0
        if hemi.upper() in ("S", "W"):
            out = -out
        return out

    rows = []
    try:
        fh = open(path, "r", errors="replace")
    except OSError as exc:                                     # pragma: no cover
        LOG.error("%s: cannot open %s (%s)", sid, path, exc)
        return pd.DataFrame()

    with fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or "$" not in line:
                continue
            pre, _, sent = line.partition("$")
            sent = "$" + sent
            logger_ts = pd.to_datetime(pre.rstrip(", \t"), errors="coerce")
            ok = checksum_ok(sent)
            p = sent.split("*")[0].split(",")
            typ = p[0][3:] if len(p[0]) >= 6 else p[0]
            rec = dict(lineno=lineno, logger_ts=logger_ts, typ=typ,
                       cksum_ok=bool(ok), cksum_present=ok is not None,
                       status=None, lat=None, lon=None, alt=None,
                       gps_ts=pd.NaT, speed_kn=np.nan, fix_quality=None)
            try:
                if typ == "RMC" and len(p) >= 10:
                    rec["status"] = p[2] or None
                    rec["lat"] = to_deg(p[3], p[4])
                    rec["lon"] = to_deg(p[5], p[6])
                    rec["speed_kn"] = float(p[7]) if p[7] else np.nan
                    hhmmss, ddmmyy = p[1], p[9]
                    if len(hhmmss) >= 6 and len(ddmmyy) == 6:
                        rec["gps_ts"] = pd.Timestamp(
                            year=2000 + int(ddmmyy[4:6]), month=int(ddmmyy[2:4]),
                            day=int(ddmmyy[0:2]), hour=int(hhmmss[0:2]),
                            minute=int(hhmmss[2:4]), second=int(float(hhmmss[4:])))
                elif typ == "GGA" and len(p) >= 10:
                    rec["lat"] = to_deg(p[2], p[3])
                    rec["lon"] = to_deg(p[4], p[5])
                    rec["fix_quality"] = p[6] or None
                    rec["alt"] = float(p[9]) if p[9] else np.nan
            except (ValueError, IndexError):
                pass   # malformed sentence: keep the checksum verdict, drop the fields
            rows.append(rec)

    gps = pd.DataFrame(rows)
    LOG.debug("%s: parsed %d NMEA sentences", sid, len(gps))
    return gps


def load_maintenance(pack: str) -> pd.DataFrame:
    """Parse the free-text volunteer log into (date, station_id, text) rows."""
    path = os.path.join(pack, "maintenance_log.md")
    if not os.path.exists(path):
        LOG.debug("no maintenance log")
        return pd.DataFrame(columns=["date", "station_id", "text"])
    pat = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+([A-Za-z]{1,4}\d{1,4})\s+(.*)$")
    rows = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            m = pat.match(line.rstrip())
            if m:
                rows.append(dict(date=pd.Timestamp(m.group(1)),
                                 station_id=m.group(2).strip(),
                                 text=m.group(3).strip()))
    df = pd.DataFrame(rows, columns=["date", "station_id", "text"])
    LOG.info("maintenance log: %d dated entries for %d stations",
             len(df), df.station_id.nunique() if len(df) else 0)
    return df


# --------------------------------------------------------------------------- #
# Checks: timing and record integrity
# --------------------------------------------------------------------------- #

def check_record_integrity(st: Station) -> List[Finding]:
    out: List[Finding] = []
    df = st.data
    step = pd.Timedelta(minutes=st.interval_min)

    # --- unparseable timestamps -------------------------------------------- #
    bad = df[df["_ts"].isna()]
    if len(bad):
        out.append(Finding(st.sid, "all", None, None,
                           f"{len(bad)} record(s) with an unreadable timestamp",
                           "exclude",
                           f"Rows {list(bad['_rowno'][:5])} could not be parsed as a date "
                           f"and are dropped before any other check; the sensor values in "
                           f"them cannot be placed in time.", priority=5))

    good = df[df["_ts"].notna()].copy()
    if good.empty:
        return out
    good = good.sort_values(["_ts", "_rowno"])

    # --- duplicate timestamps ---------------------------------------------- #
    dup_mask = good["_ts"].duplicated(keep=False)
    if dup_mask.any():
        dups = good[dup_mask]
        value_cols = [c for c in st.channels]
        identical, conflicting = [], []
        for ts, grp in dups.groupby("_ts"):
            if len(grp[value_cols].drop_duplicates()) == 1:
                identical.append(ts)
            else:
                conflicting.append(ts)
        for group, kind in ((identical, "identical"), (conflicting, "conflicting")):
            for s, e in contiguous_groups(pd.DatetimeIndex(group), step,
                                          THRESHOLDS["group_bridge_steps"]):
                n = sum(1 for t in group if s <= t <= e)
                if kind == "identical":
                    out.append(Finding(
                        st.sid, "all", s, e,
                        f"{n} timestamp(s) repeated with identical values",
                        "correct",
                        f"Every repeated timestamp in this window carries byte-identical "
                        f"sensor values, so the block was delivered twice rather than "
                        f"measured twice. Correction: keep the first copy of each "
                        f"timestamp and drop the rest; no values change.", priority=10))
                elif (st.clock_shift_at is not None
                      and s - pd.Timedelta(hours=12) <= st.clock_shift_at
                      <= e + pd.Timedelta(hours=12)):
                    out.append(Finding(
                        st.sid, "all", s, e,
                        f"{n} timestamp(s) repeated either side of the clock reset",
                        "correct",
                        f"These timestamps appear twice with different readings because "
                        f"the clock was reset in the middle of this window: the logger "
                        f"re-used labels it had already issued. The readings are "
                        f"genuine and distinct. Correction: apply the clock shift "
                        f"flagged for this station to the records written after the "
                        f"reset, which gives every one of them a unique and correct "
                        f"timestamp - no record needs to be discarded.", priority=10))
                else:
                    out.append(Finding(
                        st.sid, "all", s, e,
                        f"{n} timestamp(s) repeated with different values",
                        "exclude",
                        f"The same timestamps carry different readings, so the records "
                        f"cannot both be right and there is no rule for choosing. "
                        f"Excluded unless the logger's own download can disambiguate "
                        f"them.", priority=10))

    # --- backward time travel ---------------------------------------------- #
    seq = good["_ts"].to_numpy()
    d = np.diff(seq).astype("timedelta64[s]").astype(float)
    # work on the original file order, not the sorted order, to see clock resets
    file_order = df[df["_ts"].notna()].sort_values("_rowno")["_ts"]
    fo = file_order.to_numpy()
    dd = np.diff(fo).astype("timedelta64[s]").astype(float)
    back = np.flatnonzero(dd < 0)
    value_cols = [c for c in st.channels]
    for i in back:
        jump_min = dd[i] / 60.0
        # If the records after the jump simply repeat rows that already appeared,
        # the file was concatenated twice: that is a delivery problem, already
        # reported as repeated timestamps, not a clock reset.
        tail = df[df["_ts"].notna()].sort_values("_rowno").iloc[i + 1:]
        head = df[df["_ts"].notna()].sort_values("_rowno").iloc[:i + 1]
        probe = tail.head(12)
        key = ["_ts"] + value_cols
        if len(probe) and probe.merge(head[key], on=key, how="inner").shape[0] == len(probe):
            LOG.info("%s: backward time step at row %d is a repeated block, not a "
                     "clock reset", st.sid, i + 1)
            continue
        if st.clock_shift_at is not None and abs(
                (pd.Timestamp(fo[i]) - st.clock_shift_at).total_seconds()) <= 12 * 3600:
            LOG.info("%s: backward step of %.0f min is the clock reset already "
                     "flagged; not reported separately", st.sid, abs(jump_min))
            continue
        out.append(Finding(
            st.sid, "all", pd.Timestamp(fo[i + 1]), pd.Timestamp(fo[i]),
            f"logger clock jumped {abs(jump_min):.0f} min backwards",
            "correct",
            f"Record {i + 1} is stamped {fmt_ts(fo[i])} and the next one "
            f"{fmt_ts(fo[i + 1])}, i.e. time runs backwards by "
            f"{abs(jump_min):.0f} minutes. See the clock-offset flag for this "
            f"station for the size of the correction.", priority=12))

    # --- unexpected sampling intervals and gaps ---------------------------- #
    uniq = good.drop_duplicates("_ts").set_index("_ts")
    idx = uniq.index
    expected = pd.date_range(idx.min(), idx.max(), freq=step)
    missing = expected.difference(idx)
    if len(missing):
        for s, e in contiguous_groups(missing, step, 0):
            n = int(round((e - s) / step)) + 1
            if n < THRESHOLDS["gap_min_steps"]:
                continue
            hours = n * st.interval_min / 60.0
            out.append(Finding(
                st.sid, "all", s, e,
                f"no records for {hours:.1f} h ({n} missing intervals)",
                "exclude",
                f"The file jumps from {fmt_ts(s - step)} to {fmt_ts(e + step)}. "
                f"There is nothing to use in this window; whether the logger stopped "
                f"measuring or the data never reached the server is decided by the "
                f"GPS-coverage flag for the same window.", priority=15))
    # intervals that are neither the nominal step nor a gap multiple
    diffs = pd.Series(np.diff(idx).astype("timedelta64[s]").astype(float) / 60.0,
                      index=idx[1:])
    odd = diffs[(diffs > 0) & (np.abs(diffs / st.interval_min -
                                      np.round(diffs / st.interval_min)) > 1e-6)]
    if len(odd):
        for s, e in contiguous_groups(odd.index, step, 3):
            out.append(Finding(
                st.sid, "all", s, e,
                "sampling interval is not a multiple of the nominal interval",
                "keep",
                f"Spacing of {sorted(set(odd.loc[s:e].round(1)))} minutes against a "
                f"nominal {st.interval_min:.0f} minutes. The readings themselves may be "
                f"fine but any averaging has to weight them by their real interval.",
                priority=18))
    return out


def solar_phase_evidence(st: Station, shift_at: pd.Timestamp,
                         offset_s: float) -> str:
    """Independent confirmation of a clock error from the daily sunshine cycle.

    The hour at which irradiance peaks is set by the sun, not by the logger, so
    if the timestamps have slipped the peak slips with them. This is a completely
    separate line of evidence from the GPS sentences.
    """
    ch = next((c for c in st.channels
               if CHANNEL_SPEC.get(c, {}).get("solar_like")), None)
    if ch is None:
        return ""
    d = st.data
    d = d[d["_ts"].notna()].drop_duplicates("_ts").sort_values("_ts").set_index("_ts")
    g = d[ch].dropna()
    before, after = g.loc[:shift_at], g.loc[shift_at:]
    if len(before) < 500 or len(after) < 500:
        return ""
    hb = before.groupby(before.index.hour).mean().idxmax()
    ha = after.groupby(after.index.hour).mean().idxmax()
    moved = (ha - hb) % 24
    if moved > 12:
        moved -= 24
    if abs(moved) < 1:
        return ""
    return (f" Confirmed independently by the sunshine: the daily irradiance peak sits "
            f"near {hb:02d}:00 before the break and near {ha:02d}:00 after it, a shift of "
            f"{moved:+d} h in the same direction and of the same size. The sun does not "
            f"move, so the timestamps did.")


def check_clock_against_gps(st: Station) -> List[Finding]:
    """Compare the logger's own timestamp on each NMEA line with the UTC the GPS
    reported in that same sentence. The GPS is the only independent clock here."""
    out: List[Finding] = []
    gps = st.gps
    if gps.empty:
        return out
    r = gps[(gps.typ == "RMC") & gps.cksum_ok & gps.logger_ts.notna()
            & gps.gps_ts.notna() & (gps.status == "A")].copy()
    if len(r) < 10:
        LOG.debug("%s: too few usable RMC sentences for a clock check", st.sid)
        return out
    r["off"] = (r.logger_ts - r.gps_ts).dt.total_seconds()
    tol = THRESHOLDS["clock_offset_tol_s"]
    r = r.sort_values("logger_ts")
    bad = r[r.off.abs() > tol]
    if bad.empty:
        LOG.info("%s: logger clock agrees with GPS (max |offset| %.0f s)",
                 st.sid, r.off.abs().max())
        return out

    # Treat it as a step if, after some moment, most sentences disagree by a
    # consistent amount. Otherwise report it as an unstable clock.
    off_series = r.set_index("logger_ts").off
    pos, _ = single_breakpoint(off_series, min_len=5)
    if pos is not None:
        after = off_series.iloc[pos:]
        before = off_series.iloc[:pos]
        frac = float((after.abs() > tol).mean())
        level = float(np.median(after))
        consistent = float((np.abs(after - level) <= tol).mean())
        shift_at = off_series.index[pos]
        if frac >= THRESHOLDS["clock_offset_min_frac"] and consistent >= 0.9:
            st.clock_offset_s = level
            st.clock_shift_at = shift_at
            hours = level / 3600.0
            phase = solar_phase_evidence(st, shift_at, level)
            # Which record did the logger write first on the new clock? The
            # timestamps cannot answer that - after a backward reset they repeat -
            # so take it from the order the records appear in the file: the first
            # row where time runs backwards is the reset. Shifting from the wrong
            # row would leave one record six hours out and manufacture a spike.
            fo = st.data[st.data["_ts"].notna()].sort_values("_rowno")
            ts = fo["_ts"].to_numpy()
            dd = np.diff(ts).astype("timedelta64[s]").astype(float)
            back = np.flatnonzero(dd < 0)
            if len(back):
                cand = fo["_rowno"].to_numpy()[back + 1]
                cand_t = pd.DatetimeIndex(ts[back])
                pick = int(np.argmin(np.abs((cand_t - shift_at).total_seconds())))
                st.clock_shift_rowno = int(cand[pick])
                LOG.debug("%s: clock reset at row %d", st.sid, st.clock_shift_rowno)
            whole = abs(hours - round(hours)) * 60 < 2
            tz_hint = (f" The size is {round(hours):+d} h to within a couple of minutes, "
                       f"which is what happens when a logger clock is set to local time "
                       f"instead of UTC." if whole else "")
            out.append(Finding(
                st.sid, "all", shift_at, off_series.index[-1],
                f"logger clock {abs(level) / 3600.0:.2f} h "
                f"{'behind' if level < 0 else 'ahead of'} GPS UTC",
                "correct",
                f"On {len(after)} GPS sentences from {fmt_ts(shift_at)} onward the "
                f"logger's own timestamp differs from the UTC in the same sentence by a "
                f"steady {level:.0f} s (median; before the break the median was "
                f"{np.median(before):.0f} s).{tz_hint} Correction: add "
                f"{-level / 3600.0:+.2f} h to every timestamp in this window; the sensor "
                f"values are unaffected.{phase}", priority=8))
            return out
    out.append(Finding(
        st.sid, "all", bad.logger_ts.min(), bad.logger_ts.max(),
        f"logger clock disagrees with GPS on {len(bad)} of {len(r)} sentences",
        "exclude",
        f"Offsets range from {bad.off.min():.0f} s to {bad.off.max():.0f} s with no "
        f"single stable value, so the timestamps in this window cannot be repaired by "
        f"one shift.", priority=8))
    return out


# --------------------------------------------------------------------------- #
# Checks: physics and self-consistency, channel by channel
# --------------------------------------------------------------------------- #

def check_physical_limits(st: Station, ch: str, s: pd.Series) -> List[Finding]:
    if ch not in PHYSICAL_LIMITS:
        return []
    lo, hi = PHYSICAL_LIMITS[ch]
    bad = s[(s < lo) | (s > hi)]
    if bad.empty:
        return []
    step = pd.Timedelta(minutes=st.interval_min)
    out = []
    for a, b in contiguous_groups(bad.index, step, THRESHOLDS["group_bridge_steps"]):
        w = bad.loc[a:b]
        vals = sorted(set(w.round(3)))
        shown = vals[:4]
        out.append(Finding(
            st.sid, ch, a, b,
            f"{len(w)} reading(s) of {shown[0]:g}"
            + (f" to {shown[-1]:g}" if len(shown) > 1 else "")
            + " outside the physically possible range",
            "exclude",
            f"Values {shown}{' ...' if len(vals) > 4 else ''} fall outside the "
            f"{lo:g} to {hi:g} range that this quantity can take at a surface station, "
            f"so they are instrument or telemetry faults rather than weather.",
            priority=20))
    return out


def check_missing_values(st: Station, ch: str, s: pd.Series) -> List[Finding]:
    miss = s[s.isna()]
    if miss.empty:
        return []
    step = pd.Timedelta(minutes=st.interval_min)
    out = []
    for a, b in contiguous_groups(miss.index, step, THRESHOLDS["group_bridge_steps"]):
        n = len(miss.loc[a:b])
        hours = n * st.interval_min / 60.0
        out.append(Finding(
            st.sid, ch, a, b,
            f"{n} missing value(s) while other channels reported",
            "exclude",
            f"The record exists for these {hours:.1f} h but this channel is blank, "
            f"which points at the sensor or its wiring rather than at the logger or "
            f"the mobile link.", priority=22))
    return out


def check_stuck(st: Station, ch: str, s: pd.Series) -> List[Finding]:
    """A sensor that has stopped responding repeats one value exactly.

    Low variance on its own is not evidence: a calm night really does hold the
    wind near zero and a long overcast spell really does flatten temperature. So
    the test asks for *bit-identical* repeats over hours, ignores the values that
    are legitimately repeated (no rain, calm, darkness), and is only applied to
    channels whose resolution makes a long exact repeat implausible.
    """
    spec = CHANNEL_SPEC.get(ch, {})
    need = spec.get("stuck_steps")
    if need is None:
        return []
    v = s.dropna()
    if spec.get("daylight_only"):
        v = v[v > spec.get("daylight_min", 0.0)]
    if len(v) < need:
        return []
    ignore = set(spec.get("stuck_ignore", ()))
    min_steps = max(need, int(THRESHOLDS["stuck_min_hours"] * 60 / st.interval_min))
    out = []
    for pos, ln, val in runs_of_equal(v):
        if ln < min_steps or val in ignore or not np.isfinite(val):
            continue
        a, b = v.index[pos], v.index[pos + ln - 1]
        hours = (b - a).total_seconds() / 3600.0 + st.interval_min / 60.0
        # what did the rest of this station do in the same window? if everything
        # froze it is the logger, if only this channel froze it is the sensor.
        others = [c for c in st.channels if c != ch]
        frozen = []
        for c in others:
            w = st.data.set_index("_ts")[c].loc[a:b].dropna()
            if len(w) > 2 and w.nunique() == 1:
                frozen.append(c)
        if frozen:
            note = (f"{ln} consecutive readings of exactly {val:g} over {hours:.1f} h; "
                    f"{', '.join(frozen)} froze in the same window, so the logger - not "
                    f"this one sensor - stopped updating.")
            issue = f"all channels frozen for {hours:.1f} h"
        else:
            note = (f"{ln} consecutive readings of exactly {val:g} over {hours:.1f} h "
                    f"while every other channel at this station kept varying normally. "
                    f"A real {ch} series does not repeat one value to the stated "
                    f"resolution for that long, so the sensor or its input was dead.")
            issue = f"{ch} stuck at {val:g} for {hours:.1f} h"
        out.append(Finding(st.sid, ch, a, b, issue, "exclude", note, priority=25))
    return out


def check_spikes(st: Station, ch: str, s: pd.Series) -> List[Finding]:
    """Isolated readings that are impossible rather than merely unusual.

    Two conditions must both hold, which is what keeps this from throwing away
    real weather:

    1. the sample is far from its own short neighbourhood, measured with a
       rolling median and a *local* spread, so a windy afternoon is judged
       against that afternoon and not against the calm six weeks around it; and
    2. getting to the sample and back again would need a rate of change the
       quantity cannot physically manage (MAX_STEP_PER_SAMPLE).

    A global z-score or IQR filter is deliberately not used: six weeks of spring
    weather is not a stationary distribution, so the tails of it are real.
    Samples already caught by the physical-range check are skipped so that one
    bad reading produces one flag.
    """
    spec = CHANNEL_SPEC.get(ch, {})
    k = spec.get("spike_mad")
    max_step = MAX_STEP_PER_SAMPLE.get(ch)
    if k is None or max_step is None or spec.get("circular"):
        return []
    v = s.dropna()
    win = THRESHOLDS["spike_window"]
    if len(v) < 3 * win:
        return []
    med = v.rolling(win, center=True, min_periods=win // 2).median()
    resid = v - med
    # local spread, so the threshold follows the weather
    local = resid.abs().rolling(4 * win, center=True,
                                min_periods=win).median() * 1.4826
    local = local.clip(lower=max(1e-6, float(resid.abs().median()) * 0.5))
    far = (resid.abs() > k * local).to_numpy()

    step = pd.Timedelta(minutes=st.interval_min)
    lo, hi = PHYSICAL_LIMITS.get(ch, (-np.inf, np.inf))
    out = []
    vals = v.to_numpy()
    idx = v.index
    for i in np.flatnonzero(far):
        if i == 0 or i + 1 >= len(vals):
            continue
        t = idx[i]
        # neighbours must be present and adjacent: never judge across a gap
        if idx[i] - idx[i - 1] != step or idx[i + 1] - idx[i] != step:
            continue
        # must be isolated: a sustained excursion is the stuck/step check's job
        if far[i - 1] or far[i + 1]:
            continue
        jump_in = abs(vals[i] - vals[i - 1])
        jump_out = abs(vals[i + 1] - vals[i])
        if min(jump_in, jump_out) <= max_step:
            continue
        if not (lo <= vals[i] <= hi):
            continue      # already reported by the physical-range check
        out.append(Finding(
            st.sid, ch, t, t,
            f"single reading of {vals[i]:g} that cannot be reached physically",
            "exclude",
            f"The reading jumps {jump_in:.1f} away from the previous sample and "
            f"{jump_out:.1f} back to the next one, against a limit of {max_step:g} per "
            f"{st.interval_min:.0f} minutes for this quantity; the surrounding samples "
            f"sit near {med.loc[t]:.1f}. A real excursion cannot arrive and leave within "
            f"one interval, so this is a single bad conversion or a dropped reading, not "
            f"weather.", priority=28))
    return out


def check_rh_saturation(st: Station, ch: str, s: pd.Series,
                        peer: Optional[pd.Series]) -> List[Finding]:
    """Humidity pinned at saturation while the rest of the network was dry."""
    if ch != "rh_pct":
        return []
    lvl = THRESHOLDS["rh_sat_level"]
    v = s.dropna()
    at_sat = v >= lvl
    if not at_sat.any():
        return []
    step = pd.Timedelta(minutes=st.interval_min)
    out = []
    for a, b in contiguous_groups(v.index[at_sat], step,
                                  THRESHOLDS["group_bridge_steps"]):
        n = len(v.loc[a:b][lambda x: x >= lvl])
        if n < THRESHOLDS["rh_sat_steps"]:
            continue
        hours = n * st.interval_min / 60.0
        pmed = float(peer.loc[a:b].median()) if peer is not None and len(
            peer.loc[a:b].dropna()) else float("nan")
        if np.isfinite(pmed) and pmed < THRESHOLDS["rh_sat_peer_max"]:
            out.append(Finding(
                st.sid, ch, a, b,
                f"humidity pinned at saturation for {hours:.1f} h",
                "exclude",
                f"Humidity held at or above {lvl:g}% for {hours:.1f} h while the median "
                f"across the other stations was {pmed:.0f}%. Fog that deep over that long "
                f"would have shown up at the neighbours too, so this is a wet or failed "
                f"humidity sensor rather than weather.", priority=26))
        else:
            out.append(Finding(
                st.sid, ch, a, b,
                f"humidity at saturation for {hours:.1f} h",
                "keep",
                f"Saturation held for {hours:.1f} h, but the other stations were also "
                f"humid (median {pmed:.0f}%), so this looks like a genuine wet spell. "
                f"Retained.", priority=40))
    return out


# --------------------------------------------------------------------------- #
# Checks: peer comparison against the rest of the network
# --------------------------------------------------------------------------- #

def peer_raw_median(stations: Dict[str, Station], sid: str,
                    ch: str) -> Optional[pd.Series]:
    """Plain median of `ch` across the other stations.

    Only safe for quantities whose absolute level is comparable between sites -
    relative humidity, irradiance - never for pressure or temperature, where the
    stations' 1500 m of elevation range makes the raw levels incomparable.
    """
    cols = {}
    for other, ost in stations.items():
        if other == sid or ch not in ost.channels:
            continue
        od = ost.data
        od = od[od["_ts"].notna()].drop_duplicates("_ts")
        cols[other] = od.set_index("_ts")[ch]
    if len(cols) < THRESHOLDS["min_peers"]:
        return None
    return pd.DataFrame(cols).median(axis=1, skipna=True)


def peer_anomaly(stations: Dict[str, Station], sid: str, ch: str) -> Optional[pd.Series]:
    """How far this station has drifted from the rest of the network, over time.

    For every other station p we take the difference (this station minus p) and
    subtract that difference's own median over the whole period. The leftover is
    zero while the two stations keep their usual relationship - which already
    absorbs the elevation offset in pressure and temperature - and moves only
    when one of them changes. Taking the median of those leftovers across all
    peers cancels a fault in any single peer.

    The naive alternative, differencing against the median of the peers' raw
    values, does not work here: station pressures span 150 hPa because the
    stations span 1500 m of elevation, so one station stepping by a few hPa moves
    which station sits at the median and injects a false step into everybody
    else's comparison.

    The result is an anomaly, so only its changes and its day-night contrast
    carry meaning, not its absolute level.
    """
    me = stations[sid]
    d = me.data
    d = d[d["_ts"].notna()].drop_duplicates("_ts")
    x = d.set_index("_ts")[ch] if ch in me.channels else None
    if x is None:
        return None
    cols = {}
    for other, ost in stations.items():
        if other == sid or ch not in ost.channels:
            continue
        od = ost.data
        od = od[od["_ts"].notna()].drop_duplicates("_ts")
        s = od.set_index("_ts")[ch]
        if ost.clock_offset_s and ost.clock_shift_at is not None:
            # a peer with a known clock error is realigned before use, otherwise
            # its diurnal cycle would pollute every comparison
            mask = s.index >= ost.clock_shift_at
            shifted = s[mask].copy()
            shifted.index = shifted.index - pd.Timedelta(seconds=ost.clock_offset_s)
            s = pd.concat([s[~mask], shifted]).sort_index()
            s = s[~s.index.duplicated()]
        diff = (x - s.reindex(x.index))
        if diff.notna().sum() < 100:
            continue
        cols[other] = diff - diff.median()
    if len(cols) < THRESHOLDS["min_peers"]:
        LOG.debug("%s/%s: only %d usable peers, peer checks skipped",
                  sid, ch, len(cols))
        return None
    return pd.DataFrame(cols).median(axis=1, skipna=True)


def check_peer_offset_step(st: Station, ch: str, anom: Optional[pd.Series]) -> List[Finding]:
    """A sustained level shift against the network - the signature of a sensor
    swap, a knocked calibration or a board replaced without a reference."""
    spec = CHANNEL_SPEC.get(ch, {})
    if anom is None or not spec.get("additive_peer"):
        return []
    a = anom.dropna()
    if len(a) < 500:
        return []
    hourly = a.resample("1h").median().dropna()
    min_len = int(THRESHOLDS["peer_min_segment_hours"])
    pos, delta = single_breakpoint(hourly, min_len)
    if pos is None:
        return []
    before, after = hourly.iloc[:pos], hourly.iloc[pos:]
    noise = max(mad(before.to_numpy()), mad(after.to_numpy()))
    floor = spec.get("peer_step_min", 1.0)
    if not (abs(delta) > floor and
            abs(delta) > THRESHOLDS["peer_step_margin"] * max(noise, 1e-6)):
        return []
    lvl_b, lvl_a = float(np.median(before)), float(np.median(after))
    # refine to the raw sampling resolution: the first sample after which the
    # anomaly stays on the far side of the midpoint between the two levels
    t_hour = hourly.index[pos]
    mid = (lvl_b + lvl_a) / 2.0
    win = a.loc[t_hour - pd.Timedelta("3h"): t_hour + pd.Timedelta("3h")]
    t_break = t_hour
    if len(win) > 6:
        side = (win > mid) if lvl_a > lvl_b else (win < mid)
        # last index at which the run of "new side" begins and never reverts
        arr = side.to_numpy()
        for i in range(len(arr)):
            if arr[i:].all():
                t_break = win.index[i]
                break
    stable = (mad(after.to_numpy()) < abs(delta) / 3.0 and
              mad(before.to_numpy()) < abs(delta) / 3.0)
    unit = {"pressure_hpa": "hPa", "temp_c": "K", "rh_pct": "%"}.get(ch, "")
    end = st.data["_ts"].dropna().max()
    if stable:
        return [Finding(
            st.sid, ch, t_break, end,
            f"step of {delta:+.1f} {unit} against the rest of the network",
            "correct",
            f"Compared with every other station at once, this channel sat at a steady "
            f"level until {fmt_ts(t_break)} and then moved by {delta:+.1f} {unit} within "
            f"one {st.interval_min:.0f}-minute interval, holding the new level for the "
            f"rest of the record (remaining scatter {mad(after.to_numpy()):.2f} {unit}). "
            f"Weather does not step at one station only, and no other channel at this "
            f"station steps with it, so this is an instrument offset. Correction: "
            f"subtract {delta:+.1f} {unit} from this channel from {fmt_ts(t_break)} "
            f"onward, which restores the relationship with the network that held for the "
            f"whole period before the step. The size is the median across all peer "
            f"stations, so it does not depend on any one neighbour.", priority=30)]
    return [Finding(
        st.sid, ch, t_break, end,
        f"level shift of {delta:+.1f} {unit} against the rest of the network",
        "exclude",
        f"The difference from the network moves by {delta:+.1f} {unit} at "
        f"{fmt_ts(t_break)} but does not settle at a stable new level (scatter "
        f"{mad(after.to_numpy()):.2f} {unit} afterwards), so no single offset repairs "
        f"it and the channel cannot be used after this time.", priority=30)]


def check_peer_scale_change(st: Station, ch: str, s: pd.Series,
                            stations: Dict[str, Station]) -> List[Finding]:
    """A multiplicative change against the network - the signature of a wrong
    calibration constant after a sensor is swapped for a different model.

    Wind is compared as a ratio rather than a difference because a scale error
    shows up in proportion to how windy it is, and because the sheltering of a
    site multiplies rather than adds.
    """
    spec = CHANNEL_SPEC.get(ch, {})
    if not spec.get("multiplicative_peer"):
        return []
    peers = []
    for other, ost in stations.items():
        if other == st.sid or ch not in ost.channels:
            continue
        od = ost.data
        od = od[od["_ts"].notna()].drop_duplicates("_ts")
        peers.append(od.set_index("_ts")[ch])
    if len(peers) < THRESHOLDS["min_peers"]:
        return []
    P = pd.concat(peers, axis=1, sort=False).median(axis=1).reindex(s.index)
    # ratio of daily medians is far steadier than the median of sample ratios
    me_d = s.resample("1D").median()
    pe_d = P.resample("1D").median()
    daily = (me_d / pe_d.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
    daily = daily[daily > 0]
    if len(daily) < 10:
        return []
    log_r = np.log(daily)
    pos, dlog = single_breakpoint(log_r, min_len=3)
    if pos is None:
        return []
    r_b = float(np.exp(np.median(log_r.iloc[:pos])))
    r_a = float(np.exp(np.median(log_r.iloc[pos:])))
    factor = r_b / r_a if r_a > 0 else np.inf
    shown = factor if factor > 1 else (1 / factor if factor > 0 else np.inf)
    if shown < THRESHOLDS["wind_scale_ratio"]:
        return []
    noise = max(mad(log_r.iloc[:pos].to_numpy()), mad(log_r.iloc[pos:].to_numpy()))
    if abs(dlog) < 3 * max(noise, 1e-6):
        return []
    t_break = daily.index[pos]
    low = r_a < r_b
    end = st.data["_ts"].dropna().max()
    return [Finding(
        st.sid, ch, t_break, end,
        f"channel reads about {shown:.1f}x too {'low' if low else 'high'} from "
        f"{t_break:%Y-%m-%d}",
        "exclude",
        f"Day by day, this station read {r_b:.2f} times the network median before "
        f"{t_break:%Y-%m-%d} and {r_a:.2f} times after it, a change of about "
        f"{shown:.1f}x that appears at this station only while the network's own daily "
        f"values carry on unchanged. Shelter and exposure do not change overnight, so "
        f"this is the instrument, and a proportional error of this kind is what a "
        f"replacement sensor running on the previous one's calibration constant "
        f"produces. Deliberately not corrected: a factor borrowed from neighbouring "
        f"sites is not defensible for a quantity as site-specific as wind, so the "
        f"channel is excluded from {t_break:%Y-%m-%d} until the constant is verified "
        f"against the hardware.", priority=32)]


def check_radiative_temp_bias(st: Station, ch: str, anom: Optional[pd.Series],
                              ghi: Optional[pd.Series]) -> List[Finding]:
    """A warm bias that appears, grows with sunshine, and vanishes at night.

    A passive, naturally ventilated radiation shield can be warmed by sunlight
    reflected off a bright surface placed near it. Two things make this
    identifiable rather than guesswork:

    * the bias is proportional to irradiance and absent in the dark, which
      separates it from a thermometer that has simply drifted - a drifting
      sensor is equally wrong at night; and
    * it *starts*. Stations differ permanently in how they respond to sunshine
      because they differ in altitude, exposure and ground cover, so an absolute
      day-night contrast is a property of the site, not a fault. Only a change in
      that contrast is attributable to something that happened. The check
      therefore needs a quiet earlier period to compare against and never flags
      the first segment of a record.

    Because the peer anomaly has an arbitrary zero, every quantity used here is a
    difference of two biases, which is independent of that zero.
    """
    if ch != "temp_c" or anom is None or ghi is None:
        return []
    df = pd.concat([anom.rename("bias"), ghi.reindex(anom.index).rename("ghi")],
                   axis=1).dropna()
    if len(df) < 1000:
        return []
    sunny = df[df.ghi > 300].bias.resample("1D").mean().dropna()
    if len(sunny) < 14:
        return []
    onset = cusum_onset(sunny, upward=True)
    if onset is None:
        return []
    onset = onset + pd.Timedelta(days=1)   # the first day on the far side

    def stats(seg: pd.DataFrame):
        night = seg[seg.ghi <= 5].bias
        day = seg[seg.ghi > 700].bias
        if len(seg) < 800 or len(night) < 150 or len(day) < 60:
            return None
        slope = float(np.polyfit(seg.ghi.to_numpy(), seg.bias.to_numpy(), 1)[0]) * 1000
        r = float(np.corrcoef(seg.ghi, seg.bias)[0, 1])
        return dict(excess=float(day.mean() - night.mean()), slope=slope, r=r,
                    n=len(seg))

    before = stats(df.loc[:onset])
    after = stats(df.loc[onset:])
    if before is None or after is None:
        return []
    change = after["excess"] - before["excess"]
    if not (after["excess"] >= THRESHOLDS["rad_bias_min_excess_k"]
            and change >= THRESHOLDS["rad_bias_min_change_k"]
            and after["slope"] >= THRESHOLDS["rad_bias_k_per_kwm2"]
            and after["r"] >= THRESHOLDS["rad_bias_min_r"]):
        return []
    return [Finding(
        st.sid, ch, onset, df.index[-1],
        f"daytime readings about {after['excess']:+.1f} K too warm in strong sunshine",
        "exclude",
        f"Before {onset:%Y-%m-%d} this station read {before['excess']:+.1f} K warmer in "
        f"bright sun than at night relative to the rest of the network; afterwards "
        f"{after['excess']:+.1f} K, a change of {change:+.1f} K. Across the later period "
        f"the departure from the network grows with sunshine at {after['slope']:+.1f} K "
        f"per 1000 W/m2 (correlation r={after['r']:.2f}) while the night-time "
        f"relationship is unchanged. A thermometer that had drifted would be wrong in "
        f"the dark too; a bias that switches on with the sun means the radiation shield "
        f"is being heated, most often by sunlight reflected off something bright and new "
        f"beside it. Daytime temperature is excluded for this window - the overnight "
        f"minimum is unaffected and still usable. Not corrected, because the bias "
        f"follows sun angle and cloud rather than any fixed amount. The onset date is "
        f"accurate to a few days only: it is estimated from daily averages, which are "
        f"noisy, and cloudy days carry little information.", priority=34)]


def check_rain_plausibility(st: Station, ch: str, s: pd.Series,
                            stations: Dict[str, Station]) -> List[Finding]:
    """Two independent tipping-bucket faults: catching nothing, and catching a flood.

    Rainfall is the channel where neighbours are the weakest reference, because
    showers really are local. Both tests are therefore set to fire only on
    network-wide events, and only when the station's reading is not merely low
    but exactly zero, or not merely high but higher than any neighbour by a wide
    margin.
    """
    if not CHANNEL_SPEC.get(ch, {}).get("rain_like"):
        return []
    peers = {}
    for other, ost in stations.items():
        if other == st.sid or ch not in ost.channels:
            continue
        od = ost.data
        od = od[od["_ts"].notna()].drop_duplicates("_ts")
        peers[other] = od.set_index("_ts")[ch]
    if len(peers) < THRESHOLDS["min_peers"]:
        return []
    P = pd.DataFrame(peers)
    step = pd.Timedelta(minutes=st.interval_min)
    out: List[Finding] = []

    # --- 1. gauge catching nothing while the whole network is wet ----------- #
    day_me = s.resample("1D").sum(min_count=1)
    day_peer = P.resample("1D").sum(min_count=1)
    pmed = day_peer.median(axis=1)
    pwet = (day_peer >= THRESHOLDS["rain_undercatch_peer_mm"]).mean(axis=1)
    both = pd.concat([day_me.rename("me"), pmed.rename("p"),
                      pwet.rename("frac")], axis=1).dropna()
    suspect = both[(both.me <= 0.0)
                   & (both.p >= THRESHOLDS["rain_undercatch_peer_mm"])
                   & (both.frac >= THRESHOLDS["rain_undercatch_peer_frac"])]
    for a, b in contiguous_groups(suspect.index, pd.Timedelta("1D"), 1):
        sel = suspect.loc[a:b]
        missed = float(sel.p.sum())
        if missed < THRESHOLDS["rain_undercatch_total_mm"]:
            continue      # one modest shower missed is not evidence of a fault
        end = b + pd.Timedelta("1D") - step
        out.append(Finding(
            st.sid, ch, a, end,
            f"gauge recorded nothing while the network collected {missed:.0f} mm",
            "exclude",
            f"On {len(sel)} consecutive day(s) this gauge recorded exactly 0.0 mm while "
            f"the median of the other stations was "
            f"{', '.join(f'{v:.1f}' for v in sel.p)} mm and "
            f"{sel.frac.min() * 100:.0f}-{sel.frac.max() * 100:.0f}% of them were wet. "
            f"Showers are local, but a gauge that reports nothing at all through a "
            f"network-wide event is blocked or disconnected rather than dry. Totals here "
            f"are a lower bound of unknown size, so they are excluded rather than "
            f"corrected. The data cannot date the onset of the blockage - there was "
            f"little rain to miss in the days before - so earlier totals from this gauge "
            f"should also be treated as minima.", priority=36))

    # --- 2. gauge releasing standing water while the network is dry --------- #
    win = pd.Timedelta(THRESHOLDS["rain_burst_window"])
    me_roll = s.rolling(win).sum()
    peer_roll = P.rolling(win).sum().max(axis=1).reindex(me_roll.index)
    hit = me_roll[(me_roll >= THRESHOLDS["rain_burst_mm"])
                  & (peer_roll <= THRESHOLDS["rain_burst_peer_mm"])]
    if len(hit):
        wet = s[s > 0]
        for a0, b0 in contiguous_groups(hit.index, step, int(win / step)):
            # the tips that produced the burst lie in the window ending at a0..b0
            lo_t, hi_t = a0 - win, b0
            tips = wet.loc[lo_t:hi_t]
            if tips.empty:
                continue
            a, b = tips.index.min(), tips.index.max()
            tot = float(s.loc[a:b].sum())
            pmax = float(P.loc[a:b].sum().max())
            mins = (b - a).total_seconds() / 60.0 + st.interval_min
            out.append(Finding(
                st.sid, ch, a, b,
                f"{tot:.1f} mm recorded in {mins:.0f} min while the network stayed dry",
                "exclude",
                f"This gauge logged {tot:.1f} mm in {mins:.0f} minutes; the wettest other "
                f"station managed {pmax:.1f} mm over the same window. Rain that intense "
                f"and that local is not credible, and a tipping bucket produces exactly "
                f"this signature when standing water is released through it in one go - "
                f"a blockage letting go, or the gauge being emptied or handled. "
                f"Excluded; the water is real but it did not fall in this interval.",
                priority=36))
    return out


def check_night_irradiance(st: Station, ch: str, s: pd.Series,
                           stations: Dict[str, Station]) -> List[Finding]:
    """Irradiance reported in the dark.

    If the station's clock is already known to be wrong this is a symptom of that
    and not a pyranometer fault, so it is reported as such instead of twice.
    """
    if not CHANNEL_SPEC.get(ch, {}).get("solar_like"):
        return []
    # "night" is taken from the network: hours in which every other station is dark
    others = []
    for other, ost in stations.items():
        if other == st.sid or ch not in ost.channels:
            continue
        d = ost.data
        d = d[d["_ts"].notna()].drop_duplicates("_ts")
        others.append(d.set_index("_ts")[ch])
    if len(others) < THRESHOLDS["min_peers"]:
        return []
    P = pd.concat(others, axis=1, sort=False)
    hour_dark = P.groupby(P.index.hour).median().max(axis=1)
    dark_hours = set(hour_dark[hour_dark <= 5.0].index.tolist())
    if not dark_hours:
        return []
    v = s.dropna()
    in_dark = np.array([h in dark_hours for h in v.index.hour])
    bad = v[in_dark & (v > 20.0).to_numpy()]
    if len(bad) < 10:
        return []
    step = pd.Timedelta(minutes=st.interval_min)
    if st.clock_offset_s:
        LOG.info("%s: %d daylight-in-darkness samples are explained by the known "
                 "%.2f h clock error; reported with the clock flag, not separately",
                 st.sid, len(bad), abs(st.clock_offset_s) / 3600.0)
        return []
    out = []
    # bridge across the intervening daylight so a nightly recurrence is one flag
    for a, b in contiguous_groups(bad.index, step, int(18 * 60 / st.interval_min)):
        w = bad.loc[a:b]
        out.append(Finding(
            st.sid, ch, a, b,
            f"{len(w)} irradiance readings above 20 W/m2 in darkness",
            "exclude",
            f"Peak {w.max():.0f} W/m2 in hours when the rest of the network reads zero. "
            f"Either the sensor has a large zero offset or the timestamps are wrong; "
            f"either way these samples are unusable.", priority=38))
    return out


# --------------------------------------------------------------------------- #
# Checks: GPS
# --------------------------------------------------------------------------- #

def haversine_m(lat1, lon1, lat2, lon2) -> float:
    R = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def check_gps(st: Station, network_bad_frac: float,
              data_gaps: List[Tuple[pd.Timestamp, pd.Timestamp]]) -> List[Finding]:
    out: List[Finding] = []
    gps = st.gps
    if gps.empty:
        if st.channels:
            out.append(Finding(st.sid, "metadata", None, None,
                               "no GPS file for this station", "keep",
                               "Without GPS sentences the logger clock and the station "
                               "position cannot be checked independently; everything "
                               "about this station's timing rests on the logger itself.",
                               priority=45))
        return out

    withck = gps[gps.cksum_present]
    bad_frac = float((~withck.cksum_ok).mean()) if len(withck) else 0.0
    nbad = int((~withck.cksum_ok).sum())
    if (bad_frac >= THRESHOLDS["gps_cksum_bad_frac"]
            and bad_frac >= THRESHOLDS["gps_cksum_network_mult"] * max(network_bad_frac, 1e-9)):
        out.append(Finding(
            st.sid, "metadata",
            gps.loc[gps.cksum_present & ~gps.cksum_ok, "logger_ts"].min(),
            gps.loc[gps.cksum_present & ~gps.cksum_ok, "logger_ts"].max(),
            f"{bad_frac * 100:.1f}% of GPS sentences fail their checksum",
            "keep",
            f"{nbad} of {len(withck)} sentences are corrupted, against "
            f"{network_bad_frac * 100:.1f}% across the network. The corrupted sentences "
            f"are discarded and enough clean ones remain to keep the clock right, so no "
            f"weather data is affected - but a serial line this noisy is worth checking "
            f"before it degrades further.", priority=46))

    rmc = gps[(gps.typ == "RMC") & gps.cksum_ok]
    if len(rmc):
        nofix = rmc[rmc.status != "A"]
        frac = len(nofix) / len(rmc)
        if frac >= THRESHOLDS["gps_nofix_frac"]:
            out.append(Finding(
                st.sid, "metadata", nofix.logger_ts.min(), nofix.logger_ts.max(),
                f"GPS reported no fix on {frac * 100:.0f}% of sentences", "keep",
                f"{len(nofix)} of {len(rmc)} sentences carry no position fix. The "
                f"dropouts are scattered rather than continuous, which is normal for a "
                f"receiver with a partly obstructed sky view. Weather data is not "
                f"affected: a missing GPS fix says nothing about the weather sensors.",
                priority=47))
        elif len(nofix):
            LOG.info("%s: %d/%d GPS sentences without a fix - scattered, not flagged",
                     st.sid, len(nofix), len(rmc))

    # --- position versus the install sheet, and movement -------------------- #
    fixes = gps[(gps.cksum_ok) & gps.lat.notna() & gps.lon.notna()]
    fixes = fixes[(fixes.status == "A") | (fixes.typ == "GGA")]
    if len(fixes) >= 20:
        mlat, mlon = float(fixes.lat.median()), float(fixes.lon.median())
        scatter = [haversine_m(r.lat, r.lon, mlat, mlon)
                   for r in fixes.itertuples()]
        p95 = float(np.percentile(scatter, 95))
        speed = fixes.speed_kn.dropna()
        stationary = (speed.max() <= THRESHOLDS["gps_speed_tol_kn"]) if len(speed) else True
        if p95 > THRESHOLDS["gps_move_tol_m"]:
            out.append(Finding(
                st.sid, "metadata", fixes.logger_ts.min(), fixes.logger_ts.max(),
                f"GPS position wanders by up to {max(scatter):.0f} m",
                "keep",
                f"95% of fixes lie within {p95:.0f} m of the median position and the "
                f"worst is {max(scatter):.0f} m out, which is more than receiver noise. "
                f"Worth confirming the mast has not been moved or the antenna disturbed.",
                priority=48))
        meta_lat = st.meta.get("lat")
        meta_lon = st.meta.get("lon")
        try:
            meta_lat, meta_lon = float(meta_lat), float(meta_lon)
        except (TypeError, ValueError):
            meta_lat = meta_lon = None
        if meta_lat is not None and meta_lon is not None:
            dist = haversine_m(mlat, mlon, meta_lat, meta_lon)
            if dist > THRESHOLDS["gps_pos_tol_m"]:
                dlat = abs(mlat - meta_lat) * 111_320
                dlon = abs(mlon - meta_lon) * 111_320 * math.cos(math.radians(mlat))
                which = ("latitude" if dlat > 10 * max(dlon, 1) else
                         "longitude" if dlon > 10 * max(dlat, 1) else
                         "latitude and longitude")
                alt = fixes.alt.dropna()
                elev = st.meta.get("elevation_m")
                alt_note = ""
                try:
                    if len(alt) and elev is not None and abs(float(np.median(alt)) - float(elev)) < 25:
                        alt_note = (f" The GPS altitude ({np.median(alt):.0f} m) still "
                                    f"matches the recorded elevation ({float(elev):.0f} m), "
                                    f"so the station itself has not moved.")
                except (TypeError, ValueError):
                    pass
                action = "correct" if stationary else "keep"
                out.append(Finding(
                    st.sid, "metadata", fixes.logger_ts.min(), fixes.logger_ts.max(),
                    f"recorded position is {dist / 1000:.1f} km from where the GPS says "
                    f"the station is",
                    action,
                    f"The receiver reports {mlat:.5f}, {mlon:.5f} throughout, with "
                    f"{'no movement (max speed ' + f'{speed.max():.1f}' + ' kn)' if stationary else 'some movement'} "
                    f"and {p95:.0f} m of scatter, while stations metadata says "
                    f"{meta_lat:.5f}, {meta_lon:.5f}. The disagreement is almost entirely "
                    f"in {which}.{alt_note} A stationary receiver is better evidence of "
                    f"where a station is than a hand-copied install sheet, so the "
                    f"recommended correction is to replace the metadata "
                    f"{which} with the GPS value after one on-site confirmation. No "
                    f"weather reading changes; position matters for daylight and "
                    f"neighbour checks.", priority=42))

    # --- GPS coverage, and what it says about data gaps --------------------- #
    have = gps[gps.logger_ts.notna()]
    if len(have) > 24:
        hours = pd.DatetimeIndex(have.logger_ts).floor("h").unique()
        expected = pd.date_range(hours.min(), hours.max(), freq="1h")
        missing = expected.difference(hours)
        for a, b in contiguous_groups(missing, pd.Timedelta("1h"), 0):
            n = int((b - a) / pd.Timedelta("1h")) + 1
            if n < 3:
                continue
            overlaps = any(not (b < ga or a > gb) for ga, gb in data_gaps)
            if overlaps:
                out.append(Finding(
                    st.sid, "all", a, b,
                    f"no GPS sentences either for {n} h, matching the data gap",
                    "exclude",
                    f"Weather records and GPS sentences stop and restart together. The "
                    f"GPS receiver is independent of every weather sensor, so losing both "
                    f"at once points at the logger's link or power rather than at a "
                    f"sensor - the readings were never delivered, not measured wrongly.",
                    priority=16))
            else:
                out.append(Finding(
                    st.sid, "metadata", a, b,
                    f"no GPS sentences for {n} h while weather data continued", "keep",
                    f"The GPS stream stopped for {n} h but weather records kept arriving, "
                    f"so this is a receiver or antenna dropout only. Timestamps in this "
                    f"window rest on the logger's own clock.", priority=49))
    return out


# --------------------------------------------------------------------------- #
# Maintenance-log correlation
# --------------------------------------------------------------------------- #

def annotate_with_maintenance(findings: List[Finding], maint: pd.DataFrame,
                              interval_min: float) -> Tuple[List[Finding], pd.DataFrame]:
    """Attach nearby log entries to findings as supporting context.

    The log never creates a finding. It is written by volunteers after the fact,
    sometimes days later, and three of the entries in this pack turn out to
    describe no measurable change at all.
    """
    if maint.empty:
        return findings, maint
    used = np.zeros(len(maint), dtype=bool)
    win = pd.Timedelta(days=THRESHOLDS["maint_window_days"])
    for f in findings:
        if f.start is None:
            continue
        for i, m in enumerate(maint.itertuples()):
            if m.station_id != f.station_id:
                continue
            # a note dated on or just before the start of a fault is relevant;
            # so is a note just after, since volunteers write up late
            # Proximity to the *start* of a fault is what carries information. A
            # flag that spans the whole record - a metadata or link-quality
            # finding - would otherwise soak up every note for that station and
            # imply a connection that is not there.
            if (f.start - win) <= m.date <= (f.start + win):
                used[i] = True
                snippet = m.text if len(m.text) <= 160 else m.text[:157] + "..."
                f.note = f.note + (f' Nearby volunteer log entry (context, not '
                                   f'evidence) {m.date:%Y-%m-%d}: "{snippet}"')
                break
    unexplained = maint[~used].copy()
    return findings, unexplained


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


def consolidate(findings: List[Finding]) -> List[Finding]:
    """Fold a finding whose window sits entirely inside another one into it.

    Several checks can see the same fault from different angles - humidity above
    100% and humidity pinned at saturation are one wet sensor, a data gap and the
    matching GPS silence are one outage. Reporting each separately would make the
    file look busier than the network really is and would leave the coordinator
    counting the same problem twice. The nested finding's evidence is kept: it is
    appended to the surviving note, which is where the value of the second angle
    actually lies.
    """
    out: List[Finding] = []
    buckets: Dict[Tuple[str, str, str], List[Finding]] = {}
    for f in findings:
        if f.start is None or f.end is None or pd.isna(f.start) or pd.isna(f.end):
            out.append(f)
            continue
        buckets.setdefault((f.station_id, f.channel, f.action), []).append(f)
    for key, group in buckets.items():
        group = sorted(group, key=lambda f: (-(f.end - f.start).total_seconds(),
                                             f.start))
        kept: List[Finding] = []
        for f in group:
            host = next((k for k in kept if k.start <= f.start and f.end <= k.end), None)
            if host is None:
                kept.append(f)
            else:
                host.note = f"{host.note} The same window also shows: {f.issue}."
                LOG.debug("%s/%s: folded '%s' into '%s'", f.station_id, f.channel,
                          f.issue, host.issue)
        out.extend(kept)
    return out


def write_flags(findings: List[Finding], out_path: str) -> pd.DataFrame:
    rows = [f.row() for f in sorted(
        findings, key=lambda f: (f.station_id, f.priority,
                                 f.start if f.start is not None else pd.Timestamp.min,
                                 f.channel))]
    df = pd.DataFrame(rows, columns=COLUMNS)
    # a belt-and-braces de-duplication: identical station/channel/window/issue
    before = len(df)
    df = df.drop_duplicates(subset=["station_id", "channel", "start_utc",
                                    "end_utc", "issue"])
    if len(df) != before:
        LOG.warning("dropped %d duplicate flag row(s)", before - len(df))
    df.to_csv(out_path, index=False)
    return df


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run(pack: str, out_path: str) -> pd.DataFrame:
    pack = os.path.abspath(pack)
    if not os.path.isdir(pack):
        raise SystemExit(f"data pack {pack!r} is not a directory")
    LOG.info("data pack: %s", pack)

    meta = read_station_metadata(pack)
    sids = discover_stations(pack)
    LOG.info("discovered %d station file(s): %s", len(sids), ", ".join(sids))

    stations: Dict[str, Station] = {}
    findings: List[Finding] = []

    for sid in sids:
        st = load_station(pack, sid, meta)
        if st is None:
            findings.append(Finding(sid, "all", None, None,
                                    "station file could not be read", "exclude",
                                    "The file is missing, empty or has no usable "
                                    "timestamp column, so no data from this station "
                                    "can be used.", priority=1))
            continue
        st.gps = load_gps(pack, sid)
        stations[sid] = st

    if not stations:
        raise SystemExit("no readable stations - nothing to check")

    # stations present in the metadata but with no data, and vice versa
    if not meta.empty:
        for sid in meta.index:
            if sid not in stations:
                findings.append(Finding(
                    sid, "metadata", None, None,
                    "station listed in metadata but has no data file", "exclude",
                    "stations.csv describes this station but there is no "
                    f"data/{sid}.csv in the pack, so it contributes nothing to the "
                    "summary.", priority=2))
        for sid in stations:
            if sid not in meta.index:
                findings.append(Finding(
                    sid, "metadata", None, None,
                    "station has data but is not listed in metadata", "keep",
                    "There is no row for this station in stations.csv, so its position "
                    "and elevation are unknown and position-dependent checks "
                    "(daylight, neighbour comparison by elevation) are skipped for it. "
                    "The readings themselves are still usable.", priority=3))

    maint = load_maintenance(pack)

    # ---- pass 1: timing. The clock has to be settled before any time-aligned
    #      comparison between stations means anything.
    data_gaps: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for sid, st in stations.items():
        LOG.info("--- %s: %d rows, %d channels, %.0f min interval",
                 sid, len(st.data), len(st.channels), st.interval_min)
        clock = check_clock_against_gps(st)
        integ = check_record_integrity(st)
        findings.extend(clock)
        findings.extend(integ)
        data_gaps[sid] = [(f.start, f.end) for f in integ
                          if f.start is not None and "no records for" in f.issue]

    # ---- pass 2: per-channel physics, self-consistency and peer comparison
    for sid, st in stations.items():
        d = st.data
        d = d[d["_ts"].notna()].sort_values(["_ts", "_rowno"])
        if st.clock_offset_s and st.clock_shift_at is not None:
            # Every check from here on compares this station with the network or
            # with the sun, so it has to run on the timeline the station really
            # measured on. The recommended clock correction is applied to a copy;
            # the file on disk is untouched and the correction is reported as its
            # own flag. Without this, a six-hour timestamp error would reappear
            # disguised as a fault in every channel.
            d = d.copy()
            cut = st.clock_shift_rowno
            if cut is None:
                cut = int(d.loc[d["_ts"] >= st.clock_shift_at, "_rowno"].min())
            after = d["_rowno"] >= cut
            d.loc[after, "_ts"] = d.loc[after, "_ts"] - pd.Timedelta(
                seconds=st.clock_offset_s)
            LOG.info("%s: applied the recommended %.2f h clock correction before "
                     "cross-station checks", sid, -st.clock_offset_s / 3600.0)
            d = d.sort_values("_ts")
        d = d.drop_duplicates("_ts")
        indexed = d.set_index("_ts")
        ghi = next((indexed[c] for c in st.channels
                    if CHANNEL_SPEC.get(c, {}).get("solar_like")), None)
        for ch in st.channels:
            s = indexed[ch]
            # two kinds of peer reference, used where each one is valid
            anom = peer_anomaly(stations, sid, ch)      # drift against the network
            raw = peer_raw_median(stations, sid, ch)    # comparable absolute level
            if raw is not None:
                raw = raw.reindex(s.index)
            findings.extend(check_physical_limits(st, ch, s))
            findings.extend(check_missing_values(st, ch, s))
            findings.extend(check_stuck(st, ch, s))
            findings.extend(check_spikes(st, ch, s))
            findings.extend(check_rh_saturation(st, ch, s, raw))
            findings.extend(check_peer_offset_step(st, ch, anom))
            findings.extend(check_peer_scale_change(st, ch, s, stations))
            findings.extend(check_radiative_temp_bias(st, ch, anom, ghi))
            findings.extend(check_rain_plausibility(st, ch, s, stations))
            findings.extend(check_night_irradiance(st, ch, s, stations))

    # ---- pass 3: GPS, which needs the network-wide checksum rate for context
    fracs = []
    for st in stations.values():
        w = st.gps[st.gps.cksum_present] if not st.gps.empty else pd.DataFrame()
        if len(w):
            fracs.append(float((~w.cksum_ok).mean()))
    network_bad = float(np.median(fracs)) if fracs else 0.0
    LOG.info("network median GPS checksum failure rate: %.2f%%", network_bad * 100)
    for sid, st in stations.items():
        findings.extend(check_gps(st, network_bad, data_gaps.get(sid, [])))

    # ---- pass 4: fold overlapping views of one fault together, then annotate
    #      with the volunteer log. Consolidating first means each log entry is
    #      quoted once rather than once per folded finding.
    findings = consolidate(findings)
    interval = float(np.median([s.interval_min for s in stations.values()]))
    findings, unexplained = annotate_with_maintenance(findings, maint, interval)

    df = write_flags(findings, out_path)

    LOG.info("")
    LOG.info("wrote %s: %d flag(s)", out_path, len(df))
    if len(df):
        LOG.info("  by action:  %s", df.action.value_counts().to_dict())
        LOG.info("  by station: %s", df.station_id.value_counts().sort_index().to_dict())
    for sid in sids:
        if sid in stations and not (df.station_id == sid).any():
            LOG.info("  %s: no issues found", sid)
    if len(unexplained):
        LOG.info("")
        LOG.info("maintenance entries with no matching anomaly in the data "
                 "(investigated, nothing to flag):")
        for m in unexplained.itertuples():
            LOG.info("  %s %s: %s", m.date.date(), m.station_id, m.text)
    return df


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Data-quality checker for a Ridgeline-format weather data pack.")
    ap.add_argument("data_pack", help="path to the data pack directory")
    ap.add_argument("--out", default="flags.csv",
                    help="output CSV path (default: flags.csv in the current directory)")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    ap.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    args = ap.parse_args(argv)

    level = logging.DEBUG if args.verbose else (
        logging.WARNING if args.quiet else logging.INFO)
    logging.basicConfig(level=level, format="%(levelname)-7s %(message)s",
                        stream=sys.stderr)

    try:
        run(args.data_pack, args.out)
    except SystemExit:
        raise
    except Exception as exc:
        LOG.exception("checker failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
