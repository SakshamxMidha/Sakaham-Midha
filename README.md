Full Name: [YOUR FULL NAME]
Email: [YOUR EMAIL]
Video: [YOUR 3-MINUTE SCREEN RECORDING LINK]
Run: python checker.py ./ridgeline_data_pack

# Ridgeline Schools Weather Network — data quality review

## 1. Project overview

A data-quality checker and network health review for six weeks of readings from
eight volunteer-run automatic weather stations. `checker.py` reads a data pack,
investigates it, and writes `flags.csv`: one row per problem found, each with the
evidence for it and a recommended action. `report.html` turns that into a one- to
two-page briefing for the network coordinator, who is not a data specialist.

## 2. Problem statement

The coordinator needs two questions answered:

1. **Which data is reliable enough for the spring climate summary?**
2. **Which single station should get the one available hour of technician time?**

Nobody has checked this data before. The stations are maintained by volunteers
whose notes are informal, so the maintenance log is a source of leads, not a
list of confirmed faults — some entries describe faults that left no trace in the
data, and the single largest fault found here has no log entry at all.

**Headline answers.** The network is 99.5% complete. Seventeen issues were found
across seven stations; S01 has nothing wrong with it. Five problems can be
corrected from the data itself without anyone visiting a station. The technician
should go to **S07 (Riverbend Farm)**, whose replacement anemometer has been
reading about a quarter of the true wind since 26 March. Details are in
`report.html` and `DECISIONS.md`.

## 3. Repository structure

```
firstname-lastname/
├── checker.py          the data-quality checker (the main deliverable)
├── make_report.py      builds report.html from flags.csv + the data pack
├── flags.csv           output: one row per issue found
├── report.html         one/two-page network health report (A4, printable)
├── report.pdf          the same report, rendered
├── DECISIONS.md        the five required decision write-ups
├── README.md           this file
├── requirements.txt    pinned dependencies
├── tests/
│   └── test_checker.py 30 tests: unit + synthetic end-to-end
└── ai_logs/
    └── README.md       where the AI conversation exports go
```

The data pack is **not** in this repository and must not be committed — see
`.gitignore`.

## 4. Technologies used

Python 3 with pandas and numpy, and pytest for the tests. Nothing else: the NMEA
parser, the checksum validation and the change-point detection are all
implemented here, because the alternative was a dependency for a hundred lines of
code. All free and open source.

Developed and tested on Python 3.13 with pandas 3.0 and numpy 2.5. It should run
on Python 3.9+ and pandas 1.5+; if your pandas is older than 2.0, replace
`format="mixed"` in `load_station` with `infer_datetime_format=True`.

## 5. Installation

```bash
git clone https://github.com/[YOUR-USERNAME]/firstname-lastname.git
cd firstname-lastname
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then unzip the data pack next to the code, so that `./ridgeline_data_pack/`
contains `stations.csv`, `data/`, `gps/` and `maintenance_log.md`.

## 6. Running the checker

```bash
python checker.py ./ridgeline_data_pack
```

This writes `flags.csv` into the directory you ran the command from. The original
data pack is opened read-only and is never modified.

```bash
python checker.py ./ridgeline_data_pack --out myflags.csv -v   # verbose
python checker.py ./other_pack -q                              # warnings only
python make_report.py ./ridgeline_data_pack                    # rebuild report.html
python -m pytest tests/ -q                                     # run the tests
```

The checker discovers stations from `data/*.csv`; station ids, how many there are,
the date range and the logging interval are all read from the pack rather than
assumed. It runs on a pack with a different number of stations, different ids and
a different interval — the test suite proves this by generating exactly that.

## 7. What the checker looks for

**Record integrity.** Unreadable timestamps; timestamps repeated with identical
values (delivered twice — de-duplicate) versus repeated with different values
(ambiguous — exclude, unless a clock reset explains them); time running backwards;
gaps in the 10-minute sequence; sampling intervals that are not a multiple of the
nominal one.

**The clock, against GPS.** Each NMEA sentence carries the UTC the satellites
reported alongside the timestamp the logger wrote. A sustained disagreement is a
logger clock error, and if it settles at one stable value it can be corrected
exactly. Confirmed independently against the daily sunshine cycle, since the hour
of peak irradiance is set by the sun and not by the logger.

**Physics.** Values outside the range a quantity can physically take, with the
limits and the reasoning documented at the top of `checker.py`.

**Stuck sensors.** Bit-identical repeats over hours. Low variance alone is not
evidence — calm nights and overcast spells are real — so the test requires exact
repetition, ignores values that legitimately repeat (no rain, calm, darkness),
and distinguishes one dead sensor from a logger where everything froze at once.

**Impossible single readings.** A sample is flagged only if it is both far from
its local neighbourhood (rolling median and a *local* MAD, so a windy afternoon
is judged against that afternoon) and unreachable at the fastest rate the
quantity can physically change. No global z-score or IQR filter: six weeks of
spring weather is not a stationary distribution and its tails are real.

**Peer comparison.** For additive channels, the station's difference from *each*
other station is centred on its own median and the median of those taken; a
sustained shift is an instrument offset, correctable if it settles at a stable
level. For wind, a ratio is used instead, because a scale error grows with wind
speed — but it is never corrected from neighbours, as wind is too site-specific.

**Radiative temperature bias.** A warm bias that scales with irradiance and
vanishes at night means the radiation shield is being heated, not that the
thermometer has drifted. Only a *change* in this behaviour is flagged: stations
differ permanently in how they respond to sunshine.

**Rainfall.** Two faults, both requiring network-wide agreement before firing: a
gauge recording exactly zero through an event the whole network caught (blocked),
and a gauge recording more in minutes than any neighbour saw all day (standing
water released through the bucket).

**Humidity at saturation.** Above 100% is impossible; pinned at saturation for
hours while the network is dry is a wet or failed sensor.

**GPS.** Checksum failure rates against the network; no-fix dropouts (scattered
dropouts are normal and are *not* treated as weather-sensor failures); position
against the station metadata; whether the receiver is stationary; and whether a
GPS outage coincides with a data gap, which distinguishes a lost mobile link from
a failed sensor.

**Maintenance correlation.** Log entries are attached to findings as context, and
never create one. Entries with no matching anomaly are listed in the run log as
negative results.

## 8. The output file

`flags.csv` has exactly seven columns:

| column | meaning |
|---|---|
| `station_id` | which station |
| `channel` | the sensor column, or `all` (whole record) or `metadata` |
| `start_utc` | `YYYY-MM-DD HH:MM`, blank if the issue has no time window |
| `end_utc` | as above |
| `issue` | short description |
| `action` | `exclude`, `correct` or `keep` |
| `note` | the evidence, and for a correction, exactly what to do |

`exclude` — do not use for the purpose in hand. `correct` — a specific,
reproducible correction is given in the note. `keep` — unusual but supported, or
worth knowing without changing the data. Consecutive affected readings are
grouped into one interval, and where several checks see one fault from different
angles the rows are folded into one with the extra evidence kept in the note.

## 9. Assumptions and limitations

- **Timestamps are UTC** unless the GPS says otherwise, as the pack states.
- **Peer comparison assumes the stations share weather.** They span 1500 m of
  elevation and about 130 km, so this holds well for pressure tendency and
  temperature change, moderately for humidity, and weakly for rainfall — which is
  why the rain checks demand network-wide agreement before firing.
- **One change point per channel.** A channel with two separate offset steps will
  only have the larger reported.
- **The daytime-only exclusion is approximated by a time window.** The schema has
  one interval per row, so S04's temperature flag spans a date range while its
  note restricts it to sunlit hours. A consumer reading only the dates will
  exclude more than necessary.
- **Onset dates for gradual faults are accurate to a few days**, not to the hour.
- **Rainfall totals from a blocked gauge are minima**; the data cannot date the
  start of a blockage when there was no rain to miss beforehand.
- **`correct` is a recommendation, not an edit.** The checker never modifies the
  data pack. Applying a correction is a human decision.

## 10. What is not finished

- **`ai_logs/` contains no conversation export yet** — see `ai_logs/README.md`.
  This has to be exported and added before submission.
- **Personal details and the video link in this file are placeholders.**
- **`DECISIONS.md` contains paragraphs marked `[check]`** that must be read back
  and rewritten in my own words before submitting.
- The checker has no spatial interpolation and no reanalysis comparison; peer
  comparison is the only external reference used.
