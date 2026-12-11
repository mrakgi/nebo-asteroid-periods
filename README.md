# Nebo — rotation periods of asteroids nobody has measured

An amateur pipeline that looks for asteroid rotation periods missing from the
literature, using only open survey data: ZTF photometry (via the Fink and ALeRCE
brokers) and Gaia DR3 solar-system photometry.

Publications:

- **Research Notes of the AAS 10, 259 (2026)** — note on (2412) Wil, published,
  [doi:10.3847/2515-5172/aea158](https://doi.org/10.3847/2515-5172/aea158).
- **Minor Planet Bulletin** — periods for four asteroids ((2412), (3475), (7605),
  (9410)), accepted, in press.

This is research code as it was used, not a polished package: see *Known limitations*.

## How it works

1. **Targets** (`select_targets_bft.py`). Numbered main-belt asteroids
   (2.0 < a < 3.5 au) with absolute magnitude H 11–14.5 that have no period in the
   local snapshots of the IMCCE ssoBFT table and of the public Lightcurve Database
   (LCDB) release.
2. **Data.** ZTF photometry from Fink (one request per object, with per-observation
   geometry supplied by Fink; the series is cut by apparitions and the one with the
   most distinct nights is analysed). ALeRCE cone searches along the JPL Horizons
   ephemeris are the fallback. Gaia DR3 `sso_observation` is a second, independent
   series, with Horizons ephemerides computed for the Gaia spacecraft.
3. **Reduction.** Distance correction 5·log10(r·Δ) and a linear phase-angle correction.
4. **Periodogram.** Multi-band Lomb–Scargle on a 2–100 h grid. Both the single- and
   the double-peaked interpretation are kept; for a typical elongated body the rotation
   period is twice the light-curve period.
5. **Two series.** ZTF and Gaia have different sampling, so an alias that is strong in
   one series is often weak in the other. The product of the two periodograms
   (`combine_periods.py`) helps to discriminate aliases; agreement of the two series
   with independent support from Gaia is the strongest evidence class.
6. **Pipeline candidate.** The daily run (`run_daily.py`) first asks the live LCDB whether
   a period has appeared since the snapshot, then flags a candidate from signal strength,
   number of nights, reproducibility across halves of the nights and phase coverage, and
   reports a control asteroid with a known period. A candidate can rest on ZTF alone when
   Gaia has no usable series; a flag is a reason to look closer, not a result.
7. **Follow-up checks**, run as separate tools before anything is written up:
   - alias and harmonic discrimination (`alias_discrim.py`, `harmonic_test.py`);
   - injection–recovery of synthetic signals (`inject_recover.py`, `gaia_inject.py`);
   - null tests on shuffled data (`null_test.py`) and false-alarm probabilities
     (`ztf_fap.py`, `joint_fap.py`);
   - image cut-outs against blends with background stars (`cutout_check.py`, then
     `cutout_refit.py`);
   - a fuller novelty check against IMCCE ssoCard (`check_novelty.py`), and a manual
     literature search in ADS.
8. **Second opinion.** Candidates and the code behind them are reviewed by a second
   AI agent; no candidate is submitted without that review.

The pipeline produces period *candidates*. The adopted periods, their uncertainties and
the remaining ambiguities are the ones given in the RNAAS note and the MPB paper, not
the raw pipeline output.

Older exploratory modules (`run_transients.py`, `run_cosmos.py`) are kept for reference.

## Running it

Large inputs are not in the repository. Download into `data/`:

- the [ssoBFT table](https://ssp.imcce.fr/data/ssoBFT-latest_Asteroid.parquet)
  (about 0.8 GB) as `data/ssobft/ssoBFT-latest_Asteroid.parquet`;
- the public LCDB summary file from the Lightcurve Database (minplanobs.org) as
  `data/lcdb/lc_summary_pub.txt`.

```
pip install -r requirements.txt
python select_targets_bft.py --write 40   # creates state/ and the target queue
python run_daily.py
```

Working state (queues, caches) is written to `state/`; plots need `matplotlib`.
ATLAS forced photometry (`atlas_asteroid.py`) is an experimental library and needs your
own free ATLAS token in the `ATLAS_TOKEN` environment variable.

Code comments are in Russian.

## Known limitations

- Queue updates are not atomic and not locked: do not run the selector and the daily
  run at the same time. A transient network failure can move a target to `done`.
- External look-ups (live LCDB, survey catalogues, ATLAS) do not always distinguish
  "checked and absent" from "service unavailable" — read their output before trusting
  a novelty claim.
- Some diagnostics assume a non-empty series and fail on objects without usable data.

## License

Code — MIT (`LICENSE`). Documentation — CC BY 4.0 (`LICENSE-docs`).

---

**По-русски.** «Небо» — любительский поиск неизмеренных периодов вращения астероидов
по открытым данным ZTF и Gaia. Первая заметка вышла в Research Notes of the AAS,
статья по четырём астероидам принята и в печати в Minor Planet Bulletin. Это
исследовательский код как есть; комментарии в коде на русском.
