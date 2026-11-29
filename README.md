# Vibration Trend Classification and Onset Estimation — v1

Detector for irregularly sampled vibration series. Classifies into
`sustained_rise` / `step_stable` / `spike_recovery` / `no_change` /
`insufficient_data` and estimates onset time.

## Approach

1. **Floor/active split.** Scan log-value gaps from the bottom; take the
   highest gap (>=0.35 nats, everything below it <=0.25, cluster medians
   differ >=2.5x) as the inactive-floor threshold. Runs of >=2 consecutive
   low readings are floor; isolated lows are glitches (timestamp kept,
   value dropped). Local outliers vs a rolling median are dropped.
2. **Rules A/B.** <15 active readings or span <14d -> insufficient_data.
3. **Binning + binary segmentation** on log values (median per bin, <=600
   bins, >=0.5d width; BIC-ish penalty 3*ln(n) per split, level shift
   >=0.10 log, max 3 splits) finds candidate level changes.
4. **Onset.** Primary: crossing method — first time the median-7-filtered
   series persistently exceeds baseline*1.25 (3 consecutive above), with
   sustained-elevation validation and pre/post confirmation (>=6 pre over
   >=10d, >=7 post over >=14d); baseline = min(first-segment level,
   first-25% median). Fallback: refined segmentation breakpoint (local
   2-line fit in a +/-12d window, validated the same way). Restart
   transients fail the pre-onset requirements.
5. **Shape.** Spike test: peak > baseline*1.5 AND end level < baseline*1.4
   AND an elevated run of >=5 readings spanning >=2d above baseline*1.4.
   Else rise vs step via post-onset thirds (median last third / median
   first third > 1.25 -> sustained_rise, else step_stable). A confirmed
   change whose post-onset group fails confirmation -> insufficient_data
   (rule C / ambiguous); a tail departure with too little post data ->
   insufficient_data.
6. **Rule C.** A clear upward departure only at the very end with 2-5
   elevated tail readings spanning <7d -> insufficient_data.

## Verification

- Dev examples: 8/8 (`python3 verify.py v1` in the workspace root).
- Synthetic stress test (100 generated cases, 20 per label, with gaps,
  floor runs, glitches, cycles, restart transients): label 97/100,
  label+onset 90/100. Remaining misses are mostly generator artifacts
  (onset inside a long sampling gap, 2-reading spikes, slow-rise lag).
- Runtime: ~0.34s on a 30,000-point series (cap 1.2s/case).

Python 3.13 stdlib only. Deterministic (no randomness, no wall-clock use).
