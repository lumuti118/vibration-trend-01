"""Vibration trend classification and onset estimation.

Stdlib-only detector: floor/active split, rules A/B/C, binned binary
segmentation, crossing-based onset with sustained-elevation validation,
spike/rise/step shape tests. Deterministic."""
import json, math, statistics, os

K = '/home/hatch/workspace/makefun-agent/vibration-trend-01/kit'


def median(xs):
    return statistics.median(xs) if xs else 0.0


# ---------- cleaning ----------

def floor_threshold(vs):
    """Floor/active split. Among log-gaps that look like a floor boundary
    (gap >= 0.35 nats, everything below it tiny in absolute terms <= 0.25,
    the two clusters' medians differ by >= 2.5x), take the HIGHEST one --
    the floor cluster sits at the very bottom, so its top edge is the
    highest qualifying gap. A step's lower level is a real baseline (>> 0.25),
    so a step is never split as floor."""
    pos = sorted(v for v in vs if v > 0)
    if len(pos) < 4:
        return None
    logs = [math.log(v) for v in pos]
    best = None
    for i in range(len(logs) - 1):
        g = logs[i + 1] - logs[i]
        if g < 0.35:
            continue
        thr = math.exp((logs[i] + logs[i + 1]) / 2.0)
        low = [v for v in pos if v < thr]
        high = [v for v in pos if v >= thr]
        if not low or not high:
            continue
        if max(low) > 0.25:
            continue
        if statistics.median(high) / statistics.median(low) < 2.5:
            continue
        best = thr  # keep scanning upward; last qualifying gap wins
    return best


def clean(ts, vs):
    thr = floor_threshold(vs)
    low = [False] * len(vs)
    if thr is not None:
        low = [v < thr for v in vs]
    is_floor = [False] * len(vs)
    i = 0
    while i < len(vs):
        if low[i]:
            j = i
            while j + 1 < len(vs) and low[j + 1]:
                j += 1
            if j - i + 1 >= 2:
                for k in range(i, j + 1):
                    is_floor[k] = True
            i = j + 1
        else:
            i += 1
    act_idx = [k for k in range(len(vs)) if not is_floor[k]]
    avals = [(ts[k], vs[k]) for k in act_idx if not low[k]]
    vals = [v for _, v in avals]
    keep = []
    for idx, (t, v) in enumerate(avals):
        lo = max(0, idx - 4)
        hi = min(len(avals), idx + 5)
        neigh = sorted(vals[lo:idx] + vals[idx + 1:hi])
        if not neigh:
            keep.append((t, v))
            continue
        m = statistics.median(neigh)
        if m > 0 and (v < 0.5 * m or v > 2.5 * m):
            continue
        keep.append((t, v))
    n_active = len(act_idx)
    span = (ts[act_idx[-1]] - ts[act_idx[0]]) if n_active else 0.0
    return keep, n_active, span, thr


# ---------- binning + segmented regression ----------

def bin_series(pts, max_bins=600):
    if not pts:
        return [], []
    t0, t1 = pts[0][0], pts[-1][0]
    span = t1 - t0
    if span <= 0:
        return [t0], [median([v for _, v in pts])]
    nb = min(max_bins, max(1, len(pts) // 2))
    bw = max(span / nb, 0.5)
    nb = int(math.ceil(span / bw)) + 1
    bins = {}
    for t, v in pts:
        b = int((t - t0) / bw)
        bins.setdefault(b, []).append(v)
    bt, bv = [], []
    for b in sorted(bins):
        bt.append(t0 + (b + 0.5) * bw)
        bv.append(median(bins[b]))
    return bt, bv


class SegFit:
    def __init__(self, xs, ys):
        self.n = len(xs)
        self.px = [0.0]
        self.px2 = [0.0]
        self.py = [0.0]
        self.py2 = [0.0]
        self.pxy = [0.0]
        for x, y in zip(xs, ys):
            self.px.append(self.px[-1] + x)
            self.px2.append(self.px2[-1] + x * x)
            self.py.append(self.py[-1] + y)
            self.py2.append(self.py2[-1] + y * y)
            self.pxy.append(self.pxy[-1] + x * y)

    def sse(self, a, b):
        n = b - a
        if n <= 1:
            return 0.0
        sx = self.px[b] - self.px[a]
        sx2 = self.px2[b] - self.px2[a]
        sy = self.py[b] - self.py[a]
        sy2 = self.py2[b] - self.py2[a]
        sxy = self.pxy[b] - self.pxy[a]
        den = sx2 - sx * sx / n
        if den <= 1e-12:
            return max(0.0, sy2 - sy * sy / n)
        num = sxy - sx * sy / n
        return max(0.0, (sy2 - sy * sy / n) - num * num / den)

    def line(self, a, b):
        n = b - a
        if n <= 0:
            return 0.0, 0.0
        sx = self.px[b] - self.px[a]
        sx2 = self.px2[b] - self.px2[a]
        sy = self.py[b] - self.py[a]
        sxy = self.pxy[b] - self.pxy[a]
        den = sx2 - sx * sx / n
        if n <= 1 or den <= 1e-12:
            return sy / n, 0.0
        slope = (sxy - sx * sy / n) / den
        return sy / n, slope


def binary_segment(fit, n, min_size=5, max_splits=3):
    splits = []

    def rec(a, b, depth):
        if depth >= max_splits or b - a < 2 * min_size:
            return
        base = fit.sse(a, b)
        best = None
        for m in range(a + min_size, b - min_size + 1):
            s = fit.sse(a, m) + fit.sse(m, b)
            if best is None or s < best[0]:
                best = (s, m)
        if best is None:
            return
        s, m = best
        if base <= 1e-12:
            return
        gain = (b - a) * math.log(base / max(s, 1e-12))
        if gain < 3.0 * math.log(max(b - a, 3)):
            return
        la = fit.line(a, m)[0]
        lb = fit.line(m, b)[0]
        if abs(lb - la) < 0.10:
            return
        splits.append(m)
        rec(a, m, depth + 1)
        rec(m, b, depth + 1)

    rec(0, n, 0)
    return sorted(splits)


# ---------- onset estimators ----------

def smoothed(pts, win=7):
    """Median-filtered log values per raw reading."""
    vs = [math.log(max(v, 1e-12)) for _, v in pts]
    h = win // 2
    out = []
    for i in range(len(vs)):
        lo = max(0, i - h)
        hi = min(len(vs), i + h + 1)
        out.append(median(vs[lo:hi]))
    return out


def sustained_elev(pts, t_on, b0_log, need=5, window=7):
    """After t_on, are most of the next `window` smoothed readings still
    above b0*1.12? Rejects brief transients that decay back to baseline."""
    sm = smoothed(pts)
    idx = [k for k, (t, _) in enumerate(pts) if t >= t_on][:window]
    if len(idx) < 3:
        return False
    above = sum(1 for k in idx if sm[k] > b0_log + math.log(1.12))
    return above >= min(need, len(idx))


def crossing_onset(pts, b0_log):
    """First time the smoothed series persistently exceeds b0*1.25.
    Returns (onset, post_fail): post_fail is set when a candidate passes
    pre + sustained elevation but fails the post-onset confirmation
    (tail departure -> insufficient_data). Skips early transients."""
    sm = smoothed(pts)
    thr = b0_log + math.log(1.25)
    i = 0
    while i < len(pts):
        if sm[i] > thr and i + 2 < len(pts) and sm[i + 1] > thr and sm[i + 2] > thr:
            t_on = pts[i][0] if i == 0 else (pts[i - 1][0] + pts[i][0]) / 2.0
            pre = [p for p in pts if p[0] < t_on]
            post = [p for p in pts if p[0] >= t_on]
            pre_ok = len(pre) >= 6 and pre[-1][0] - pre[0][0] >= 10
            post_ok = len(post) >= 7 and post[-1][0] - post[0][0] >= 14
            if pre_ok and post_ok and sustained_elev(pts, t_on, b0_log):
                return t_on, None
            if pre_ok and sustained_elev(pts, t_on, b0_log) and not post_ok:
                return None, t_on
            j = i
            while j < len(pts) and sm[j] > thr:
                j += 1
            i = j
            continue
        i += 1
    return None, None


def refine_onset(pts, t_b):
    """Local 2-line fit on raw log values in [t_b-12, t_b+12]; best breakpoint."""
    win = [(t, math.log(max(v, 1e-12))) for t, v in pts
           if abs(t - t_b) <= 12]
    if len(win) < 8:
        return t_b
    xs = [t for t, _ in win]
    ys = [y for _, y in win]
    fit = SegFit(xs, ys)
    base = fit.sse(0, len(win))
    best = (base, None)
    for m in range(3, len(win) - 2):
        s = fit.sse(0, m) + fit.sse(m, len(win))
        if s < best[0]:
            best = (s, m)
    if best[1] is None:
        return t_b
    m = best[1]
    return (xs[m - 1] + xs[m]) / 2.0


def thirds_ratio(pts, onset):
    """median(last third of post-onset) / median(first third). >1.25 => still rising."""
    post = [v for t, v in pts if t >= onset]
    if len(post) < 6:
        return 1.0
    n = len(post)
    first = median(post[:max(1, n // 3)])
    last = median(post[-max(1, n // 3):])
    return (last / first) if first > 0 else 1.0


def raw_peak_end(pts):
    """peak = max of median-filtered log values; end = median of last 20%."""
    sm = smoothed(pts)
    peak = max(sm) if sm else 0.0
    k = max(1, len(sm) // 5)
    end = median(sm[-k:]) if sm else 0.0
    return peak, end


def check_post(pts, t_on):
    """Post-onset confirmation: >=7 readings spanning >=14d; else ambiguous."""
    post = [p for p in pts if p[0] >= t_on]
    pre = [p for p in pts if p[0] < t_on]
    if len(pre) < 6 or (pre and pre[-1][0] - pre[0][0] < 10):
        return 'pre'
    if len(post) < 7 or (post and post[-1][0] - post[0][0] < 14):
        return 'post'
    return None


# ---------- classification ----------

def classify(ts, vs):
    pts, n_active, span_active, thr = clean(ts, vs)
    if n_active < 15 or span_active < 14:
        return 'insufficient_data', None, {'why': 'A/B', 'n_active': n_active,
                                            'span': round(span_active, 1)}
    if len(pts) < 8:
        return 'insufficient_data', None, {'why': 'too few clean'}
    bt, bv = bin_series(pts)
    ly = [math.log(max(v, 1e-12)) for v in bv]
    fit = SegFit(bt, ly)
    splits = binary_segment(fit, len(bt))
    bounds = [0] + splits + [len(bt)]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        lvl, slope = fit.line(a, b)
        segs.append({'a': a, 'b': b, 't0': bt[a], 't1': bt[b - 1],
                     'lvl': lvl, 'slope': slope})
    base_lvl = segs[0]['lvl'] if segs else ly[0]
    _first25 = median([math.log(max(v, 1e-12)) for _, v in pts[:max(1, len(pts) // 4)]])
    base_lvl = min(base_lvl, _first25)
    peak, end_lvl = raw_peak_end(pts)

    # --- candidate onsets: refined segmentation breakpoints (validated) ---
    seg_cands = []
    post_fail = None
    for si in range(len(segs) - 1):
        if segs[si + 1]['lvl'] - segs[si]['lvl'] < 0.10:
            continue
        t_b = (segs[si]['t1'] + segs[si + 1]['t0']) / 2.0
        t_r = refine_onset(pts, t_b)
        if check_post(pts, t_r) is None and sustained_elev(pts, t_r, base_lvl):
            seg_cands.append(t_r)
        elif check_post(pts, t_r) == 'post' and post_fail is None:
            post_fail = t_r  # tail departure, unconfirmed; decide later
    seg_onset = min(seg_cands) if seg_cands else None

    # --- onset: crossing primary, refined segmentation fallback ---
    onset, cross_post = crossing_onset(pts, base_lvl)
    if onset is None:
        onset = seg_onset
    if onset is None:
        # peak test for a spike the segmentation missed
        if peak - base_lvl > math.log(1.6) and end_lvl - base_lvl < math.log(1.4):
            onset, cross_post = crossing_onset(pts, base_lvl)
        if onset is None:
            pf = cross_post if cross_post is not None else post_fail
            if pf is not None:
                return 'insufficient_data', None, {'why': 'post req',
                                                   't_b': round(pf, 2)}
            return 'no_change', None, {'splits': splits,
                                        'segs': [(round(s['lvl'], 2), round(s['slope'], 3)) for s in segs]}
    if onset is not None and check_post(pts, onset) == 'post':
        return 'insufficient_data', None, {'why': 'post req', 'onset': round(onset, 2)}

    # --- shape ---
    # pre-onset baseline: median log of the 10 cleaned readings before onset
    pre_pts = [p for p in pts if p[0] < onset][-10:]
    pre_lvl = median([math.log(max(v, 1e-12)) for _, v in pre_pts]) if pre_pts else base_lvl
    # sustained elevated run from onset (smoothed > pre*1.4)
    sm = smoothed(pts)
    run_n = 0
    run_span = 0.0
    run_t0 = None
    for k, (t, v) in enumerate(pts):
        if t >= onset and sm[k] > pre_lvl + math.log(1.4):
            if run_t0 is None:
                run_t0 = t
            run_n += 1
            run_span = t - run_t0
        elif run_n > 0:
            break
    if peak - pre_lvl > math.log(1.5) and end_lvl - pre_lvl < math.log(1.4) \
            and run_n >= 5 and run_span >= 2.0:
        return 'spike_recovery', onset, {'splits': splits, 'via': 'peak',
                                         'peak': round(peak - pre_lvl, 2),
                                         'end': round(end_lvl - pre_lvl, 2),
                                         'run': (run_n, round(run_span, 1))}
    tr = thirds_ratio(pts, onset)
    if tr > 1.25:
        return 'sustained_rise', onset, {'splits': splits,
                                         'thirds': round(tr, 2)}
    return 'step_stable', onset, {'splits': splits,
                                  'thirds': round(tr, 2)}


# ---- entry point: batch runner for the make.fun harness ----
# Reads every *.in in MAKEFUN_INPUT_DIR (default /input), writes the
# matching *.out JSON line to MAKEFUN_OUTPUT_DIR (default /output).

def _run():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), 'r', encoding='utf-8') as f:
                data = json.load(f)
            ts = [float(t) for t in data['timestamps']]
            vs = [float(v) for v in data['values']]
            label, onset, _dbg = classify(ts, vs)
            if onset is not None:
                onset = min(max(onset, ts[0]), ts[-1])
        except Exception:
            label, onset = 'no_change', None
        with open(os.path.join(out_dir, stem + '.out'), 'w', encoding='utf-8') as f:
            json.dump({'label': label, 'onset_time': onset}, f)
            f.write('\n')


if __name__ == '__main__':
    _run()
