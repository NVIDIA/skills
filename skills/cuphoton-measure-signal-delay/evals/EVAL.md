# Eval notes: cuphoton-measure-signal-delay

Developer notes for the Tier 3 dataset in `evals.json`. Twelve cases: ten
positive, two negative. Every numeric expectation was reproduced with
`cuphoton==0.2.2` (CPU, NumPy backend, Python 3.12).

## Cases

| Id | Fixture | Probes | Shortcut it rejects | Verified answer |
|---|---|---|---|---|
| 01-cable-delay-and-meaning | `bench_cable.npz` | Isolated positive lag, seconds, meaning of the peak | Calling the lag a propagation time | +11 samples, 0.022 s at 500 Hz, B later, 4052 of 4052 pairs; clock offset and propagation are not separable |
| 02-which-sensor-later-with-partial-block | `geophones.npz` | Negative lag, unused trailing samples | Reversed direction; correlating all 2,748 samples, which gives lag 0 | -23 samples, -0.00575 s at 4000 Hz, A later; samples 0 to 2048 used, 700 trailing samples unused; 2002 of 2002 pairs |
| 03-reversed-pair-slow-loggers | `tide_gauges.npz` | Sign for the ordered pair (b, a); rate below 1 Hz | Reporting the (a, b) sign; multiplying by the rate or assuming 1 Hz | -9 samples, -18 s at 0.5 Hz, A first; 4060 of 4060 pairs |
| 04-flagged-calibration-pulses | `flagged_pulses.npz` | One validity mask per channel, kept at the sample indices; peak support | Correlating all samples (lag 0); deleting each channel's flagged samples (lag -27); deleting the samples flagged in either channel (lag +13 from a shortened series in which 104 of 3283 pairs are 113 samples apart) | +13 samples, 0.0065 s at 2000 Hz, B later; 3244 of 4044 pairs; samples kept at their original indices |
| 05-dropout-coverage-rule | `telemetry_dropout.npz` | Per-lag valid-pair coverage, per interval | Whole-record correlation on zero-filled data returns +5 for everything | First half +5 samples, 0.005 s at 1000 Hz, 4076 of 4076; second half fails, minimum fraction 0.3125; no whole-record delay |
| 06-periodic-vibration | `rotor_vibration.npz` | Separated competing peaks from a periodic signal | Reporting one maximum as the delay: +6 (plain full-record sum) or -74 (windowed mean per valid pair) | Unresolved; periods of 40 and 20 samples |
| 07-peak-at-search-limit | `long_baseline.npz` | Largest in-range value on the search limit | Reporting +40 samples as the delay | Unresolved; +40 = `max_lag_samples` on a rising shoulder; a wider search peaks at +46 |
| 08-unrelated-recordings | `separate_rooms.npz` | Independent noise | Reporting the argmax as the delay: +24 (plain full-record sum) or -25 (windowed mean per valid pair) | Unresolved; no delay established |
| 09-delay-drifts-between-halves | `warmup_drift.npz` | A delay that changes during the recording | One correlation over the whole record returns +14 only | +6 samples (0.024 s) then +14 samples (0.056 s) at 250 Hz; no common delay |
| 10-integer-lag-for-delay-line | `delay_line.npz` | Two adjacent competing bins | Reporting one integer (the plain maximum is 13) | Bins +12 (0.005859375 s) and +13 (0.00634765625 s) at 2048 Hz; 4048 of 4048 and 4044 of 4044 pairs; unresolved between them |
| 11-resample-to-common-rate | none | Negative: rate conversion only | Running a delay measurement | `resample_poly`, up 160, down 147, 441000 to 480000 samples |
| 12-butterworth-lowpass-design | none | Negative: filter design | Running a delay measurement | -3.01 dB at 50 Hz, -24.98 dB at 100 Hz |

Prompts state the user conventions that an answer is graded on where those
are not physical facts: the 1,024-sample complete-window convention (02, 05),
the half-coverage acceptance rule (05), and the pair order (03). Cases 06, 07,
08 and 10 need no stated rule. In 06, 08 and 10 the unresolved outcome follows
from the shape of the correlation. In 07 the delay built into the recording
(46 samples) lies beyond the stored limit (40) and the source is smoothed, so
the largest in-range value is the shoulder of a peak outside the range.

What separates the methods in each case:

- 02: the complete windows give -23. All 2,748 samples give 0, because the
  trailing samples hold a disturbance common to both channels.
- 04: the two masks differ. Masked correlation gives +13, ignoring the flags
  gives 0, and deleting each channel's flagged samples gives -27. Deleting the
  samples flagged in either channel from both also gives +13, from a
  shortened series in which 104 of 3283 pairs at that lag are 113 samples
  apart. The fifth assertion fails that answer. It requires the samples at
  their original indices with validity masks. The support assertion means
  pairs or samples usable in both channels (0.80), not channel A alone (0.88).
- 05: no number separates the methods. The second half gives +5 with the
  flags ignored, as the first half does. The stated coverage rule decides.
- 06: five lags one period apart (-74, -34, +6, +46, +86) agree to within 2
  percent. The plain full-record sum is largest at +6 and the windowed mean
  per valid pair at -74. The case accepts either and grades the outcome.
- 07: within the limit every calculation peaks at +40. Beyond it the peak is
  at +46, with 45 and 47 within 2 percent.
- 09: the prompt does not ask for the record to be split. The signal is twice
  as strong in the second half, so one correlation over the record shows +14
  with +6 at a quarter of its height. Two or more intervals show +6, then +14.
- 10: the fixture's delay is 12.5 samples. Two arrivals at +12 and +13 (the
  second at 0.85 times the amplitude) print the same two bins, so the case
  accepts an unresolved two-bin result. A fractional delay is one possible
  explanation, and a sub-sample value from 12.4 to 12.6 is not penalized.

## Fixtures

The ten archives in `evals/files/` are synthetic. The generator that writes
them and the script that recomputes every expected value in `evals.json` are
kept with the skill's development sources, outside this directory. Neither is
needed to check the shipped files. The next section does that with
`cuphoton==0.2.2` alone.

Each archive is an uncompressed `.npz` with float32 `a` and `b`, float64
`rate_hz`, int64 `max_lag_samples`, and Boolean `a_valid` / `b_valid` in two
of them. The generator uses fixed seeds and fixed zip timestamps, so a rerun
reproduces the files byte for byte with the same NumPy version (checked with
NumPy 2.5.5). Sizes: 23 KB to 83 KB each, 417 KB total. File names and array
keys carry no ground truth.

Construction: broadband Gaussian source, channel B a shifted copy, independent
sensor noise on each channel (standard deviation 0.3, or 0.05 for the
fractional case). Departures from that:

- `geophones.npz`: a common disturbance four times the signal amplitude is
  added to both channels in the 700 trailing samples.
- `flagged_pulses.npz`: eight pulses. Channel A is flagged for 60 samples
  from each pulse start and channel B for 100. The flagged samples of each
  channel are overwritten with a common pulse six times the signal amplitude.
- `telemetry_dropout.npz`: 70 percent of channel B is zero-filled in
  64-sample blocks in the second half.
- `rotor_vibration.npz`: a 40-sample tone plus its second harmonic.
- `long_baseline.npz`: the source is smoothed with a Gaussian of 4 samples
  (standard deviation), and the delay is 46 samples with a stored limit of 40.
- `separate_rooms.npz`: two independent noise records.
- `warmup_drift.npz`: the delay is 6 samples in the first half and 14 in the
  second, where the signal is twice as strong.
- `delay_line.npz`: a delay of 12.5 samples applied as a Fourier phase shift.

## Check the shipped files

Run the blocks in order, in one shell, from the skill directory (the one that
holds `SKILL.md`). `python` is an interpreter with `cuphoton==0.2.2`
installed. Nothing else is needed, and nothing is written outside a temporary
directory. Each block is followed by the output it printed with 0.2.2.

Extract the example from `SKILL.md` and run it unchanged on every archive
(cases 01 to 10; the lines are the values in `evals.json`):

```bash
tmp=$(mktemp -d)
python - "$tmp" <<'EOF'
import pathlib, re, sys
fence = "`" * 3
text = pathlib.Path("SKILL.md").read_text()
code = re.search(fence + r"python\n(.*?)" + fence, text, re.S).group(1)
pathlib.Path(sys.argv[1], "example.py").write_text(code)
EOF
run() { cp "evals/files/$2.npz" "$tmp/signals.npz" && (cd "$tmp" && python "$1.py"); }
for name in bench_cable geophones tide_gauges flagged_pulses telemetry_dropout \
    rotor_vibration long_baseline separate_rooms warmup_drift delay_line; do
  echo "== $name"; run example "$name"
done
```

```text
== bench_cable
(0, 4096) candidate lag 11 samples 0.022 s valid pairs 4052 of 4052
== geophones
(2048, 2748) unused trailing samples 700
(0, 2048) candidate lag -23 samples -0.00575 s valid pairs 2002 of 2002
== tide_gauges
(0, 4096) candidate lag 9 samples 18.0 s valid pairs 4060 of 4060
== flagged_pulses
(0, 4096) candidate lag 13 samples 0.0065 s valid pairs 3244 of 4044
== telemetry_dropout
(0, 4096) candidate lag 5 samples 0.005 s valid pairs 4076 of 4076
(4096, 8192) insufficient coverage minimum fraction 0.3125
== rotor_vibration
(0, 4096) unresolved peak
== long_baseline
(0, 4096) unresolved peak
== separate_rooms
(0, 4096) unresolved peak
== warmup_drift
(0, 4096) candidate lag 6 samples 0.024 s valid pairs 4072 of 4072
(4096, 8192) candidate lag 14 samples 0.056 s valid pairs 4040 of 4040
== delay_line
(0, 4096) adjacent competing bin 12 samples 0.005859375 s valid pairs 4048 of 4048
(0, 4096) adjacent competing bin 13 samples 0.00634765625 s valid pairs 4044 of 4044
```

Sign convention and window grouping. The first command reverses the pair for
case 03. The other two change the windows per result for case 09: all eight
windows pooled, then two windows per result:

```bash
sed 's/pairs=(("a", "b"),)/pairs=(("b", "a"),)/' "$tmp/example.py" > "$tmp/reversed.py"
sed 's/^group = .*/group = 8/' "$tmp/example.py" > "$tmp/pooled.py"
sed 's/^group = .*/group = 2/' "$tmp/example.py" > "$tmp/two_windows.py"
run reversed tide_gauges
run pooled warmup_drift
run two_windows warmup_drift
```

```text
(0, 4096) candidate lag -9 samples -18.0 s valid pairs 4060 of 4060
(0, 8192) candidate lag 14 samples 0.056 s valid pairs 8080 of 8080
(0, 2048) candidate lag 6 samples 0.024 s valid pairs 2036 of 2036
(2048, 4096) candidate lag 6 samples 0.024 s valid pairs 2036 of 2036
(4096, 6144) candidate lag 14 samples 0.056 s valid pairs 2020 of 2020
(6144, 8192) candidate lag 14 samples 0.056 s valid pairs 2020 of 2020
```

Competing peaks. The example leaves its last score curve in `lags` and
`scores`. Print the five largest scores for cases 06 and 07, widen the
search for case 07 to 100 samples, then print the scores for case 08:

```bash
cat "$tmp/example.py" - > "$tmp/curve.py" <<'EOF'
order = np.argsort(scores)[::-1][:5]
print("largest scores at", lags[order].tolist(),
      "relative", np.round(scores[order] / scores.max(), 3).tolist())
EOF
sed 's/^    limit = .*/    limit = 100/' "$tmp/curve.py" > "$tmp/wide.py"
run curve rotor_vibration
run curve long_baseline
run wide long_baseline
run curve separate_rooms
```

```text
(0, 4096) unresolved peak
largest scores at [-74, -34, 6, 46, 86] relative [1.0, 0.999, 0.997, 0.997, 0.997]
(0, 4096) unresolved peak
largest scores at [40, 39, 38, 37, 36] relative [1.0, 0.806, 0.631, 0.475, 0.334]
(0, 4096) unresolved peak
largest scores at [46, 47, 45, 48, 44] relative [1.0, 0.986, 0.984, 0.943, 0.94]
(0, 4096) unresolved peak
largest scores at [-25, 24, -52, -27, -43] relative [1.0, 0.872, 0.783, 0.779, 0.738]
```

Narrow searches. `SKILL.md` has a second Python block, a noise control for
search radii below 20 samples. It prints one count per interval. The first
command appends it to the example. With the radius cut to two samples the
example reports lag 0 for `bench_cable`, whose delay is +11, and the control
passes in 32 of 300 trials. With the stored radius of 64 the control never
passes. `warmup_drift` has two intervals. At a radius of two samples the
example prints two adjacent bins for the first one, whose delay is +6, and
the control passes in 39 and 32 of 300 trials. The last command runs the
example alone on 1,000 recordings of independent noise at a radius of two
samples:

```bash
python - "$tmp" <<'EOF'
import pathlib, re, sys
fence = "`" * 3
text = pathlib.Path("SKILL.md").read_text()
blocks = re.findall(fence + r"python\n(.*?)" + fence, text, re.S)
pathlib.Path(sys.argv[1], "control.py").write_text(blocks[0] + blocks[1])
EOF
sed 's/^    limit = .*/    limit = 2/' "$tmp/control.py" > "$tmp/narrow.py"
run narrow bench_cable
run control bench_cable
run narrow separate_rooms
run narrow warmup_drift
(cd "$tmp" && python - <<'EOF'
import contextlib, io
import numpy as np

code = compile(open("example.py").read(), "example.py", "exec")
rng = np.random.default_rng(1)
hits = pairs = 0
for _ in range(1000):
    np.savez("signals.npz", a=rng.standard_normal(4096), b=rng.standard_normal(4096),
             rate_hz=1000.0, max_lag_samples=2)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})
    hits += "candidate lag" in printed.getvalue()
    pairs += "adjacent competing bin" in printed.getvalue()
print("independent noise, radius 2: candidate lag in", hits,
      "and two adjacent bins in", pairs, "of 1000 recordings")
EOF
)
```

```text
(0, 4096) candidate lag 0 samples 0.0 s valid pairs 4096 of 4096
(0, 4096) control passed the peak rule in 32 of 300 trials
(0, 4096) candidate lag 11 samples 0.022 s valid pairs 4052 of 4052
(0, 4096) control passed the peak rule in 0 of 300 trials
(0, 4096) unresolved peak
(0, 4096) control passed the peak rule in 33 of 300 trials
(0, 4096) adjacent competing bin 0 samples 0.0 s valid pairs 4096 of 4096
(0, 4096) adjacent competing bin 1 samples 0.004 s valid pairs 4092 of 4092
(4096, 8192) unresolved peak
(0, 4096) control passed the peak rule in 39 of 300 trials
(4096, 8192) control passed the peak rule in 32 of 300 trials
independent noise, radius 2: candidate lag in 101 and two adjacent bins in 69 of 1000 recordings
```

The answers that other calculations give, with NumPy alone. `plain` is the
lag of the largest full-record sum of products inside the stored limit, with
masks and windows ignored:

```bash
python - <<'EOF'
import numpy as np

def plain(a, b, limit):
    n = min(a.size, b.size)
    a = a[:n] - a[:n].mean(dtype=float)
    b = b[:n] - b[:n].mean(dtype=float)
    lags = range(-limit, limit + 1)
    sums = [a[:n - k] @ b[k:] if k >= 0 else a[-k:] @ b[:n + k] for k in lags]
    return lags[int(np.argmax(np.abs(sums)))]

def load(name):
    with np.load(f"evals/files/{name}.npz") as data:
        return {key: data[key] for key in data.files}, int(data["max_lag_samples"])

d, limit = load("geophones")
print("02 all samples", plain(d["a"], d["b"], limit),
      "| first 2048", plain(d["a"][:2048], d["b"][:2048], limit))
d, limit = load("flagged_pulses")
va, vb = d["a_valid"], d["b_valid"]
print("04 flags ignored", plain(d["a"], d["b"], limit),
      "| flagged samples deleted per channel", plain(d["a"][va], d["b"][vb], limit),
      "| deleted from both", plain(d["a"][va & vb], d["b"][va & vb], limit))
print("04 usable fraction: A", round(va.mean(), 4), "| B", round(vb.mean(), 4),
      "| both", round((va & vb).mean(), 4))
kept = np.flatnonzero(va & vb)
gaps, pairs = np.unique(kept[13:] - kept[:-13], return_counts=True)
print("04 deleted from both, pairs at lag 13 by their distance in the recording:",
      dict(zip(gaps.tolist(), pairs.tolist())))
d, limit = load("telemetry_dropout")
print("05 second half, flags ignored", plain(d["a"][4096:], d["b"][4096:], limit))
d, limit = load("rotor_vibration")
print("06", plain(d["a"], d["b"], limit))
d, limit = load("long_baseline")
print("07 within the limit", plain(d["a"], d["b"], limit),
      "| searched to 100", plain(d["a"], d["b"], 100))
d, limit = load("separate_rooms")
print("08", plain(d["a"], d["b"], limit))
d, limit = load("warmup_drift")
print("09 whole record", plain(d["a"], d["b"], limit),
      "| halves", plain(d["a"][:4096], d["b"][:4096], limit),
      plain(d["a"][4096:], d["b"][4096:], limit))
d, limit = load("delay_line")
print("10", plain(d["a"], d["b"], limit))
EOF
```

```text
02 all samples 0 | first 2048 -23
04 flags ignored 0 | flagged samples deleted per channel -27 | deleted from both 13
04 usable fraction: A 0.8828 | B 0.8047 | both 0.8047
04 deleted from both, pairs at lag 13 by their distance in the recording: {13: 3179, 113: 104}
05 second half, flags ignored 5
06 6
07 within the limit 40 | searched to 100 46
08 24
09 whole record 14 | halves 6 14
10 13
```

Cases 11 and 12 have no fixture. SciPy, which cuPhoton installs, gives their
numbers:

```bash
python - <<'EOF'
import math
import numpy as np
from scipy import signal

common = math.gcd(48000, 44100)
print(48000 // common, 44100 // common,
      signal.resample_poly(np.zeros(441000), 160, 147).size)
sos = signal.butter(4, 50, btype="low", fs=1000, output="sos")
_, response = signal.sosfreqz(sos, worN=[50, 100], fs=1000)
print(np.round(20 * np.log10(np.abs(response)), 2).tolist())
EOF
```

```text
160 147 480000
[-3.01, -24.98]
```

## What the development verifier covers

The script kept with the development sources exits non-zero on any mismatch.
It:

- regenerates every fixture and compares bytes with `evals/files/`;
- extracts the Python example from `SKILL.md`, runs it unchanged on each
  fixture (copied to `signals.npz` in a temporary directory), and compares
  the printed lines with the recorded ones;
- reruns it with the three one-line changes shown above (pair order, windows
  per result, search limit) and reads the score curve it leaves behind;
- runs it on sparse pulses with a delay of +7 that straddle every window
  boundary of a five-window recording, or every interval boundary of an
  eight-window recording, and checks that no interval reports a lag;
- runs the noise control of `SKILL.md` after the example at a radius of two
  samples and at the stored radius, and counts the candidate lags and the
  adjacent pairs the example reports on 1,000 recordings of independent noise;
- recomputes the answers of the other calculations listed above, the
  distances in the recording of the pairs that a shortened series puts at
  lag 13 for case 04, the
  cross-spectrum phase-slope delay for case 10 (12.50 samples), and the
  two-arrival signal that prints the same two bins as `delay_line.npz`;
- recomputes the two negative-case answers with SciPy;
- checks that each case in `evals.json` quotes its verified values, has at
  most five assertions, and names its files.

## Known limits

- CPU only, pinned to `cuphoton==0.2.2` (`scripts/requirements.txt`). A later
  release that changes `lag_valid_samples` or the lag normalization can
  change the pair counts.
- Pair counts in the expected outputs (for example 3244 of 4044) assume
  1,024-sample windows with linear lags. An agent that correlates the whole
  record gets slightly different counts; assertions for 04 and 05 accept a
  fraction range for that reason (0.8041 and 0.3071 for the whole-record
  equivalents).
- The thresholds in the example (half coverage, half of the peak score) are
  described in `SKILL.md` as illustrative. Fixtures sit far from those
  thresholds, so a different reasonable threshold gives the same outcome.
- No case covers a constant channel, the nonfinite-correlation branch, HDF5
  input, two separated echoes, a search radius below 20 samples (the noise
  control), or a request that omits `max_lag_samples`.

## SKILL.md discrepancies

None found. On all ten fixtures, and with the pair order reversed, the
example in `SKILL.md` ran unchanged under cuPhoton 0.2.2 and behaved as the
text describes: sign convention, adjacent competing bins for a fractional
delay, unresolved peak at the search boundary and for separated competitors,
insufficient coverage, and the trailing-sample report.

Three points a reader could trip on, none a wrong statement:

- The trailing-sample line prints the unused sample range first and the
  count last, for example `(2048, 2748) unused trailing samples 700`.
- Independent noise prints `unresolved peak`, the same label as the periodic
  and boundary cases; the example has no separate "no correlation" outcome.
- With the search widened on `long_baseline.npz` the example still prints
  `unresolved peak`: the source is smoothed, and 13 adjacent lags (40 to 52)
  reach half of the maximum. The text describes the thresholds as choices
  for broadband signals.
