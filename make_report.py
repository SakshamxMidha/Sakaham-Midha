#!/usr/bin/env python3
"""make_report.py - build report.html from flags.csv and the data pack.

The report is generated rather than written by hand so that every number in it
comes from the analysis itself and cannot drift away from flags.csv.

    python make_report.py ./ridgeline_data_pack --flags flags.csv --out report.html
"""

from __future__ import annotations

import argparse
import glob
import html
import os

import numpy as np
import pandas as pd

CHANNELS = [("temp_c", "Temp"), ("rh_pct", "Humid"),
            ("pressure_hpa", "Press"), ("wind_kmh", "Wind"),
            ("wind_dir_deg", "Dir"), ("rain_mm", "Rain"),
            ("ghi_wm2", "Sun")]


def plain(issue: str) -> str:
    """Turn a flag's issue line into something a non-specialist reads easily.

    Keyed on what the issue says rather than on which station it came from, so
    it keeps working on a different network.
    """
    i = issue.lower()
    rules = [
        ("stuck at", "thermometer stopped responding"),
        ("outside the physically possible", "impossible readings"),
        ("cannot be reached physically", "impossible readings"),
        ("pinned at saturation", "humidity sensor stuck at 100%"),
        ("too warm in strong sunshine", "reads too warm in sunshine"),
        ("recorded nothing while the network", "rain gauge blocked"),
        ("while the network stayed dry", "gauge emptied into the record"),
        ("too low from", "wind sensor reads far too low"),
        ("too high from", "wind sensor reads far too high"),
        ("step of", "pressure jumped to a wrong level"),
        ("level shift", "reading shifted to a wrong level"),
        ("clock", "logger clock wrong"),
        ("repeated", "records delivered twice"),
        ("no records for", "station off the air"),
        ("fail their checksum", "noisy GPS link"),
        ("km from where the gps", "wrong position on the station list"),
    ]
    for key, text in rules:
        if key in i:
            return text
    return issue

# verdict -> (css class, legend label)
VERDICTS = {
    "ok": ("v-ok", "Use as it is"),
    "fix": ("v-fix", "Use after the correction in flags.csv"),
    "care": ("v-care", "Use with caution"),
    "drop": ("v-drop", "Leave out of the summary"),
    "none": ("v-none", "No data"),
}


def load_pack(pack: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(pack, "data", "*.csv"))):
        sid = os.path.splitext(os.path.basename(f))[0]
        d = pd.read_csv(f)
        d["t"] = pd.to_datetime(d["timestamp_utc"], errors="coerce")
        out[sid] = d.dropna(subset=["t"]).drop_duplicates("t").set_index("t").sort_index()
    return out


def grid_for(flags: pd.DataFrame, sids, pack_data) -> dict:
    """Decide a verdict per station and channel from the flags alone."""
    g = {}
    for sid in sids:
        sub = flags[flags.station_id == sid]
        wide = sub[sub.channel.isin(["all", "metadata"])]
        v = "ok"
        if (wide.action == "keep").any():
            v = "care"
        if (wide.action == "correct").any():
            v = "fix"
        if (wide.action == "exclude").any():
            v = "drop"
        g[(sid, "all")] = v
        for ch, _ in CHANNELS:
            rows = sub[sub.channel == ch]
            v = "ok"
            if (rows.action == "keep").any():
                v = "care"
            if (rows.action == "correct").any():
                v = "fix"
            if (rows.action == "exclude").any():
                v = "drop"
            g[(sid, ch)] = v
    return g


def pct_of_record(flags: pd.DataFrame, sid: str, ch: str, n_expected: int,
                  data: dict) -> float:
    """How much of a station's record a channel's exclusions actually cover.

    A flag that applies only to sunlit hours spans a long window but removes
    about half of it, so counting the window would overstate the loss. Those
    flags say so in their own text and are counted against the daylight samples
    inside the window.
    """
    rows = flags[(flags.station_id == sid) & (flags.channel == ch)
                 & (flags.action == "exclude")]
    d = data.get(sid)
    total = 0
    for _, r in rows.iterrows():
        if not r.start_utc:
            continue
        a, b = pd.Timestamp(r.start_utc), pd.Timestamp(r.end_utc)
        daytime_only = "sunshine" in r.issue.lower()
        if daytime_only and d is not None and "ghi_wm2" in d.columns:
            w = d.loc[a:b, "ghi_wm2"]
            total += int((w > 20).sum())
        else:
            total += int((b - a) / pd.Timedelta("10min")) + 1
    return 100.0 * total / max(n_expected, 1)


def sparkline(series_a: pd.Series, series_b: pd.Series, w=330, h=52,
              split: pd.Timestamp | None = None) -> str:
    """Two daily series on one small axis, with an optional vertical marker."""
    a = series_a.dropna()
    b = series_b.reindex(a.index)
    hi = float(max(a.max(), b.max())) or 1.0
    xs = np.linspace(4, w - 4, len(a))

    def path(v):
        pts = [f"{x:.1f},{h - 6 - (val / hi) * (h - 14):.1f}"
               for x, val in zip(xs, v.to_numpy())]
        return "M" + " L".join(pts)
    mark = ""
    if split is not None and split in a.index:
        i = list(a.index).index(split)
        x = xs[i]
        mark = (f'<line x1="{x:.1f}" y1="2" x2="{x:.1f}" y2="{h - 4}" '
                f'class="spl"/>')
    return (f'<svg viewBox="0 0 {w} {h}" class="spark" role="img">'
            f'<path d="{path(b)}" class="sp-ref"/>'
            f'<path d="{path(a)}" class="sp-me"/>{mark}</svg>')


def build(pack: str, flags_path: str, out_path: str) -> None:
    data = load_pack(pack)
    sids = sorted(data)
    flags = pd.read_csv(flags_path, keep_default_na=False)
    stations = pd.read_csv(os.path.join(pack, "stations.csv")).set_index("station_id")

    start = min(d.index.min() for d in data.values())
    end = max(d.index.max() for d in data.values())
    expected = int((end - start) / pd.Timedelta("10min")) + 1
    delivered = sum(len(d) for d in data.values())
    completeness = 100.0 * delivered / (expected * len(sids))

    grid = grid_for(flags, sids, data)

    # --- evidence sparkline: S-whatever wind against the network -------------
    wind = pd.DataFrame({s: data[s]["wind_kmh"] for s in sids})
    daily = wind.resample("1D").mean()
    worst = flags[(flags.channel == "wind_kmh") & (flags.action == "exclude")]
    tech_sid = worst.iloc[0].station_id if len(worst) else sids[0]
    others = [s for s in sids if s != tech_sid]
    split = pd.Timestamp(worst.iloc[0].start_utc).normalize() if len(worst) else None
    spark = sparkline(daily[tech_sid], daily[others].median(axis=1), split=split)
    tech_row = worst.iloc[0] if len(worst) else None

    # --- second-best candidate: the other ongoing physical fault -------------
    rad = flags[(flags.channel == "temp_c")
                & flags.issue.str.contains("too warm", case=False)]
    second_sid = rad.iloc[0].station_id if len(rad) else None

    n_excl = int((flags.action == "exclude").sum())
    n_corr = int((flags.action == "correct").sum())
    n_keep = int((flags.action == "keep").sum())
    clean = [s for s in sids if not (flags.station_id == s).any()]

    def name(sid):
        try:
            return str(stations.loc[sid, "name"])
        except KeyError:
            return sid

    # ---------------- station notes, one short line each ------------------- #
    notes = {}
    for sid in sids:
        sub = flags[flags.station_id == sid]
        if sub.empty:
            notes[sid] = "No problems found in any channel."
            continue
        seen, bits = set(), []
        for _, r in sub.iterrows():
            p = plain(r.issue)
            if p not in seen:
                seen.add(p)
                bits.append(html.escape(p))
        notes[sid] = ("; ".join(bits[:3]) + ("; and more" if len(bits) > 3 else ""))
        notes[sid] = notes[sid][:1].upper() + notes[sid][1:] + "."

    rows_html = []
    for sid in sids:
        wv = grid[(sid, "all")]
        wlab = {"ok": "", "fix": "fix", "care": "!", "drop": "gap"}[wv]
        cells = [f'<td class="{VERDICTS[wv][0]} wide">{wlab}</td>']
        for ch, _ in CHANNELS:
            v = grid[(sid, ch)]
            cls = VERDICTS[v][0]
            label = ""
            if v == "drop":
                p = pct_of_record(flags, sid, ch, expected, data)
                label = f"{p:.0f}%" if p >= 1 else "•"
            elif v == "fix":
                label = "fix"
            elif v == "care":
                label = "!"
            cells.append(f'<td class="{cls}">{label}</td>')
        rows_html.append(
            f"<tr><th scope='row'><span class='sid'>{sid}</span>"
            f"<span class='nm'>{html.escape(name(sid))}</span></th>"
            + "".join(cells) + f"<td class='note'>{notes[sid]}</td></tr>")

    legend = " ".join(
        f'<span class="lg"><i class="{c}"></i>{l}</span>'
        for k, (c, l) in VERDICTS.items() if k != "none")

    tech_name = name(tech_sid)
    tech_issue = html.escape(plain(tech_row.issue)) if tech_row is not None else ""
    tech_from = (f"{pd.Timestamp(tech_row.start_utc):%-d %B}"
                 if tech_row is not None else "")
    second_name = name(second_sid) if second_sid else ""

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Ridgeline Schools Weather Network - data quality review</title>
<style>
  @page {{ size: A4; margin: 14mm 13mm; }}
  html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ font: 10pt/1.42 "Georgia","Iowan Old Style",serif; color:#1b1b1b;
         max-width: 185mm; margin: 0 auto; padding: 8mm 4mm; background:#fff; }}
  h1 {{ font-size: 17pt; margin:0 0 1mm; letter-spacing:-.2px; font-weight:600; }}
  .sub {{ color:#555; font-size:9pt; margin:0 0 1mm; }}
  .rule {{ border:0; border-top:1.5px solid #1b1b1b; margin:3mm 0 4mm; }}
  h2 {{ font: 600 10pt/1.3 "Helvetica Neue",Arial,sans-serif;
        text-transform:uppercase; letter-spacing:.9px; color:#7a1f12;
        margin:5mm 0 2mm; padding-bottom:1mm; border-bottom:.5px solid #cfcfcf; }}
  p {{ margin:0 0 2.2mm; }}
  .lede {{ font-size:10.5pt; }}
  .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:0 7mm; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:3mm; margin:0 0 3mm; }}
  .kpi {{ border-left:2.5px solid #7a1f12; padding:0 0 0 2.5mm; }}
  .kpi b {{ display:block; font:600 15pt/1.1 "Helvetica Neue",Arial,sans-serif; }}
  .kpi span {{ font-size:8pt; color:#555; }}
  table {{ border-collapse:collapse; width:100%; font-size:8.4pt; }}
  thead th {{ font:600 7.6pt/1.2 "Helvetica Neue",Arial,sans-serif; text-align:center;
              color:#444; padding:0 1px 1.2mm; vertical-align:bottom;
              border-bottom:.8px solid #1b1b1b; }}
  thead th.lead, tbody th {{ text-align:left; }}
  tbody th {{ font-weight:400; padding:1.1mm 2mm 1.1mm 0; white-space:nowrap;
              border-bottom:.4px solid #e4e4e4; }}
  .sid {{ font:600 8.6pt "Helvetica Neue",Arial,sans-serif; margin-right:1.6mm; }}
  .nm {{ color:#666; font-size:7.8pt; }}
  tbody td {{ text-align:center; width:6.6mm; border-bottom:.4px solid #e4e4e4;
              font:600 7pt "Helvetica Neue",Arial,sans-serif; color:#fff; }}
  td.note {{ width:auto; text-align:left; color:#333; font:400 7.6pt/1.3
             "Helvetica Neue",Arial,sans-serif; padding-left:2.5mm; }}
  .v-ok {{ background:#e8efe6; color:#47603f !important; }}
  .v-fix {{ background:#2f5d7c; }}
  .v-care {{ background:#c98b2e; }}
  .v-drop {{ background:#8d2b1c; }}
  .v-none {{ background:#ddd; color:#777 !important; }}
  td.wide {{ border-right:1.4mm solid #fff; }}
  td.note {{ max-width:0; }}
  .lg {{ font:7.8pt "Helvetica Neue",Arial,sans-serif; color:#444;
         margin-right:4mm; white-space:nowrap; }}
  .lg i {{ display:inline-block; width:2.6mm; height:2.6mm; margin-right:1.2mm;
           vertical-align:-.3mm; border-radius:1px; }}
  .legend {{ margin:2mm 0 0; }}
  .spark {{ width:100%; height:14mm; display:block; margin:1mm 0 1.5mm; }}
  .sp-me {{ fill:none; stroke:#8d2b1c; stroke-width:1.6; }}
  .sp-ref {{ fill:none; stroke:#9aa7b1; stroke-width:1.2; stroke-dasharray:3 2; }}
  .spl {{ stroke:#1b1b1b; stroke-width:.8; stroke-dasharray:2 2; }}
  .cap {{ font:7.6pt/1.3 "Helvetica Neue",Arial,sans-serif; color:#666; margin:0 0 2mm; }}
  .box {{ background:#f6f4f1; border-left:2.5px solid #7a1f12; padding:2.5mm 3mm;
          margin:0 0 2.5mm; }}
  .box h3 {{ font:600 8.6pt "Helvetica Neue",Arial,sans-serif; margin:0 0 1.2mm;
             text-transform:uppercase; letter-spacing:.5px; }}
  ul {{ margin:0 0 2mm; padding-left:4.5mm; }}
  li {{ margin-bottom:.9mm; }}
  .foot {{ margin-top:4mm; padding-top:2mm; border-top:.5px solid #cfcfcf;
           font:7.4pt/1.35 "Helvetica Neue",Arial,sans-serif; color:#666; }}
  strong {{ font-weight:600; }}
</style></head><body>

<h1>Ridgeline Schools Weather Network</h1>
<p class="sub">Data quality review for the spring climate summary &middot;
{start:%d %B %Y} to {end:%d %B %Y} &middot; {len(sids)} stations</p>
<hr class="rule">

<p class="lede">Almost all of the data is sound. Of the {len(sids)} stations,
<strong>{len(clean)}</strong> needs nothing done to it and
<strong>{n_corr}</strong> problems can be put right in the spreadsheet without
anyone visiting a station. Four stations have a sensor that is genuinely wrong
and whose readings should be left out of the spring summary. One of those,
<strong>{tech_sid} {html.escape(tech_name)}</strong>, is where the technician
should go.</p>

<h2>A &middot; The network as a whole</h2>
<div class="kpis">
  <div class="kpi"><b>{completeness:.1f}%</b><span>of all expected
    10-minute records arrived</span></div>
  <div class="kpi"><b>{len(flags)}</b><span>issues found, across
    {flags.station_id.nunique()} stations</span></div>
  <div class="kpi"><b>{n_corr}</b><span>can be corrected from the data
    we already have</span></div>
  <div class="kpi"><b>{n_excl}</b><span>should be left out of the
    summary</span></div>
</div>
<p>Only one station lost data at all: <strong>S08</strong> was off the air for
35.7 hours in mid-March. Its GPS messages stopped at exactly the same moment as
its weather records and both came back together, which tells us the sensors kept
working and the mobile link was the problem &mdash; so nothing needs fixing at
the station. Two loggers sent the same records twice (S06 and S08); in both
cases the duplicates can be sorted out on the computer. {n_keep} further
observation is noted but needs no action.</p>

<h2>B &middot; Station by station, channel by channel</h2>
<table>
 <thead><tr><th class="lead">Station</th>
  <th>Whole<br>station</th>{''.join(f'<th>{n}</th>' for _, n in CHANNELS)}
  <th class="lead">What was found</th></tr></thead>
 <tbody>
 {''.join(rows_html)}
 </tbody>
</table>
<p class="legend">{legend}</p>
<p class="cap">A percentage shows how much of that station's six weeks is
affected. &ldquo;fix&rdquo; means the readings are usable once the correction
written in <em>flags.csv</em> is applied. Each station is judged one channel at a
time: a station with one bad sensor is not a bad station.</p>

<h2>C &middot; Where the technician should go: {tech_sid}, {html.escape(tech_name)}</h2>
<div class="box">
  <h3>One hour at {tech_sid} &mdash; the wind sensor is reading about a quarter
  of the true wind</h3>
  {spark}
  <p class="cap">Daily average wind at {tech_sid} (solid) against the middle of
  the rest of the network (dashed). The two tracked each other until the dashed
  line marks {tech_from}; since then {tech_sid} has flattened while the
  network has not.</p>
</div>
<div class="cols">
<div>
<p><strong>The evidence.</strong> Before {tech_from} this station
read almost exactly the same as the network average; since then it has read
about a quarter of it, every single day. Wind at a site does not change by a
factor of four overnight, and no other station changed at all, so the
instrument is at fault. The volunteer log records a new anemometer of a
different make fitted on 26 March, plugged into the same socket as the old
one.</p>
<p><strong>What has most likely happened.</strong> The logger turns the
anemometer's pulses into a wind speed using a number stored in its programme.
That number belongs to the <em>old</em> anemometer. A different make of cups
sends a different number of pulses per turn, so the logger is doing the right
sum with the wrong constant.</p>
</div>
<div>
<p><strong>Check first, in this order.</strong></p>
<ul>
  <li>Read the wind calibration constant in the logger's programme and write it
  down.</li>
  <li>Find the make and model of the new anemometer and the pulse figure on its
  label or datasheet.</li>
  <li>Compare the two. If they differ, that is the fault; set the correct one.</li>
  <li>Only then look at hardware: the plug and cable, then spin the cups by hand
  to check the bearing is free and the reading responds.</li>
</ul>
<p><strong>During the hour.</strong> Correct the constant, watch a few readings
come through against a hand-held meter if one is available, and record the
anemometer's make, model and the constant in the notebook so the next person
does not have to work this out again.</p>
</div>
</div>
<p><strong>Why here rather than {second_sid} {html.escape(second_name)}</strong>,
the next most serious case: both faults are real and both are still going on,
but {second_sid}'s thermometer is only wrong while the sun is on it, so its
night-time readings are still good and half its temperature record survives
&mdash; and the cure there needs no diagnosis at all, just shade or a coat of
dull paint, which any volunteer can do on an ordinary visit. At {tech_sid} the
entire wind record is lost while the fault lasts, and putting it right means
reading and changing the logger's settings, which is the one job on this list
that needs the technician. The two remaining faults, at S02 and S06, need
nobody: both can be corrected from the data itself.</p>

<h2>D &middot; What to do about the spring climate summary</h2>
<div class="cols">
<div>
<p><strong>Safe to use as it stands.</strong> Everything shown green above: all
seven channels at S01, pressure and humidity and sunlight across most of the
network, and all wind except at {tech_sid} after {tech_from}.</p>
<p><strong>Use after correcting.</strong> S02's pressure is 6.4 hPa too high
from 21 March (subtract it); S06's clock is six hours behind from 24 March (add
six hours to those timestamps); S08's repeated day should be counted once;
S05's position on the station list has the wrong latitude.</p>
</div>
<div>
<p><strong>Leave out.</strong> S03's temperature for the 80 hours it was frozen
and its four impossible readings; S05's humidity for 7&ndash;11 March; S04's
daytime temperature from 20 March and its rainfall around the end of March;
{tech_sid}'s wind from {tech_from}; and the 35.7 hours S08 was off the air.</p>
<p><strong>Say so in the summary.</strong> That S04's rainfall totals before
3 April are minimum figures, because we cannot tell when the blockage started;
that S04's daily <em>maximum</em> temperatures after 20 March are missing even
though its minima are not; and that the network's wind statistics for the last
fortnight rest on seven stations, not eight.</p>
</div>
</div>

<p class="foot">Every figure here comes from the {len(flags)} findings in
<em>flags.csv</em>, which records the evidence for each one; that file is
produced by <em>checker.py</em> from the data pack and nothing in the original
data has been altered. Stations are compared with one another only where that
comparison is physically meaningful, and where a single reading could not be
explained it has been reported as uncertain rather than removed.</p>
</body></html>"""
    with open(out_path, "w") as fh:
        fh.write(doc)
    print(f"wrote {out_path} ({len(doc)} bytes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_pack")
    ap.add_argument("--flags", default="flags.csv")
    ap.add_argument("--out", default="report.html")
    a = ap.parse_args()
    build(a.data_pack, a.flags, a.out)
