import json, math, os
from pathlib import Path


def med(a):
    """Median for the short lists used by the classifier."""
    n = len(a)
    if n == 0:
        return 0.0
    if n == 1:
        return a[0]
    b = sorted(a)
    middle = n // 2
    if n & 1:
        return b[middle]
    return (b[middle - 1] + b[middle]) * 0.5


def window_med(raw, start, end):
    """Median of a local window, specialized for the maximum size five."""
    n = end - start
    if n == 1:
        return raw[start]
    if n == 2:
        return (raw[start] + raw[start + 1]) * 0.5
    if n == 3:
        a, b, c = raw[start], raw[start + 1], raw[start + 2]
        return a + b + c - min(a, b, c) - max(a, b, c)
    if n == 4:
        a, b, c, d = raw[start], raw[start + 1], raw[start + 2], raw[start + 3]
        return (a + b + c + d - min(a, b, c, d) - max(a, b, c, d)) * 0.5
    a, b, c, d, e = (raw[start], raw[start + 1], raw[start + 2],
                      raw[start + 3], raw[start + 4])
    return sorted((a, b, c, d, e))[2]


def classify(t, raw):
    n = len(raw)
    if n < 4:
        return {"label": "insufficient_data", "onset_time": None}
    # Local median removes isolated sensor glitches while keeping their timestamps.
    x = []
    for i, v in enumerate(raw):
        start = max(0, i - 2); end = min(n, i + 3)
        q = window_med(raw, start, end)
        x.append(q if (v > q * 8 or v < q / 8) else v)
    # A low floor is inactive only when it is one short contiguous operating gap.
    lo, hi = min(x), max(x)
    inactive = [False] * n
    if hi > 0 and hi / max(lo, 1e-12) > 8:
        cut = lo * 3.0
        runs = []
        s = None
        for i, v in enumerate(x + [hi]):
            if i < n and v <= cut:
                if s is None: s = i
            elif s is not None:
                runs.append((s, i)); s = None
        if runs:
            # Repeated low/high levels are operating regimes; only a single
            # central blocked interval is inactive.
            central = [z for z in runs if z[0] > n//10 and z[1] < 9*n//10]
            if len(central) == 1 and central[0][1] - central[0][0] <= max(8, n // 4):
                a,b=central[0]; inactive[a:b] = [True] * (b-a)
            # A long floor run at the beginning is a startup gap.  Short
            # alternating low readings remain active operating levels.
            a, b = runs[0]
            if a == 0 and b >= 8 and b < n // 3:
                inactive[a:b] = [True] * b
    act = [i for i in range(n) if not inactive[i]]
    if len(act) < 15 or t[act[-1]] - t[act[0]] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    # Repeated low/high readings are a normal operating cycle, not a trend.
    operating = med([x[j] for j in act])
    low = sum(x[i] < operating * .45 for i in act)
    high = sum(x[i] > operating * 1.35 for i in act)
    def run_count(predicate):
        count = 0
        inside = False
        for i in act:
            now = predicate(x[i])
            if now and not inside:
                count += 1
            inside = now
        return count
    low_runs = run_count(lambda v: v < operating * .45)
    high_runs = run_count(lambda v: v > operating * 1.35)

    if len(act) < 20:
        k = max(3, len(act)//10)
    else:
        k = max(4, len(act)//12)
    # Segment medians are stable under uneven sampling and autocorrelation.
    seg = []
    for a in range(0, len(act), k):
        ids = act[a:a+k]
        seg.append((ids, med([x[i] for i in ids])))
    if len(seg) < 4:
        return {"label": "no_change", "onset_time": None}
    vals = [max(v, 1e-12) for _,v in seg]
    m = len(vals)
    q = max(2, m//5)
    base = med(vals[:q]); end = med(vals[-q:])
    initial = max(base, 1e-12)
    # Find the largest persistent departure from the prefix baseline.
    best = None
    for j in range(2, m-1):
        before = med(vals[max(0,j-q):j])
        after = med(vals[j:min(m,j+q)])
        score = abs(math.log(after/before))
        if best is None or score > best[0]: best = (score, j, before, after)
    score, j, before, after = best
    final_ratio = end / initial
    peak = max(vals)
    peak_j = vals.index(peak)
    # Ratios use log distance, which handles both small and large amplitudes.
    dynamic = math.log(max(vals)/min(vals))
    # Several alternating departures with no persistent regime are a cycle.
    mid = (min(vals) * max(vals)) ** 0.5
    transitions = sum((vals[i] < mid) != (vals[i-1] < mid)
                      for i in range(1, m))
    # A middle peak followed by a lower, sustained level is a recovery.
    if (1 <= peak_j < m - 2 and peak / initial > 1.5
            and transitions < 6
            and end < peak * .82 and 1.4 < end / initial < 5.0):
        onset_seg = max(1, peak_j - 1)
        label = "spike_recovery"
    # A late departure cannot satisfy the confirmation gate.
    elif final_ratio > 10.0 and j >= m - 9:
        return {"label": "insufficient_data", "onset_time": None}
    if dynamic < 0.20 or abs(math.log(final_ratio)) < 0.16 and score < 0.28:
        return {"label": "no_change", "onset_time": None}
    # A middle elevation followed by return toward the earlier regime is a spike.
    if 1 <= peak_j < m-2 and peak / initial > 1.35 and end / initial < 1.30:
        onset_seg = max(1, peak_j - 1)
        label = "spike_recovery"
    elif final_ratio > 1.10 and score > .10:
        # A continuing rise has a positive late slope; a stable step does not.
        late = vals[-q:]
        early_late = med(late[:max(1, len(late)//2)])
        late_late = med(late[max(1, len(late)//2):])
        if late_late / max(early_late,1e-12) > 1.14 and peak_j >= m-2:
            label, onset_seg = "sustained_rise", max(1, j-2)
        else:
            label = "step_stable"
            # Ignore a temporary floor departure when locating a later
            # persistent plateau; its first stable segment brackets onset.
            onset_seg = max(1, j + 1 if final_ratio > 3.0 else j - 1)
    else:
        return {"label": "no_change", "onset_time": None}
    if (1 <= peak_j < m - 2 and peak / initial > 1.5
            and transitions < 6 and end < peak * .82
            and 1.4 < end / initial < 5.0):
        label, onset_seg = "spike_recovery", max(1, peak_j - 1)
    if transitions >= 4 and label == "step_stable" and peak_j < m - 2:
        return {"label": "no_change", "onset_time": None}
    pre = [i for ids,_ in seg[:onset_seg] for i in ids]
    post = [i for ids,_ in seg[onset_seg:] for i in ids]
    if len(pre) < 6 or len(post) < 7 or t[pre[-1]] - t[pre[0]] < 10 or t[post[-1]] - t[post[0]] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    left = pre[-1]; right = post[0]
    # Rule C applies only after the regular detector found no earlier change.
    if onset_seg >= m - 2:
        tail = len(post)
        if 2 <= tail <= 5 and t[act[-1]] - (t[pre[-1]] + t[post[0]]) / 2 < 7:
            return {"label": "insufficient_data", "onset_time": None}
    # A repeated return to both operating levels is a cycle, not a step.
    if (label == "step_stable" and final_ratio < 3.0
            and low >= 8 and high >= 8
            and low_runs >= 2 and high_runs >= 2
            and min(low, high) / max(low, high) > .35):
        return {"label": "no_change", "onset_time": None}
    return {"label": label, "onset_time": (t[left] + t[right]) / 2.0}


def main():
    src = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    dst = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")); dst.mkdir(parents=True, exist_ok=True)
    for p in src.glob("*.in"):
        try:
            d = json.loads(p.read_text())
            out = classify(d["timestamps"], d["values"])
        except Exception:
            out = {"label": "insufficient_data", "onset_time": None}
        (dst / (p.stem + ".out")).write_text(json.dumps(out, separators=(",", ":")) + "\n")

if __name__ == "__main__":
    main()
