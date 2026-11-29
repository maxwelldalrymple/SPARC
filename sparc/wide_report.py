"""The wide comparison: SPARC-dev-8 (with dev-7 and dev-6) against 12 standard models on 12 data sets, accuracy and
every speed measure, in one report.

    python -m sparc.wide_report        (reads results/benchmarks/*_benchmark_wide-<data>_run01.json and *_wide-timing_*)

Writes results/benchmarks/<date_time>_wide-comparison_15-models-12-sets_run01.md and .pdf. Accuracy comes from the
side-by-side runs (5 seeds per model and data set); speed and size come from the timing run (MNIST, seed 1, each
model alone, so no model's clock is slowed by another).
"""

import json
import math
import statistics as st
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from .benchmark_pdf import CHROME

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "results" / "benchmarks"
SETS = ["mnist", "fashion", "kmnist", "emnist", "svhn", "cifar10", "organamnist", "organcmnist", "octmnist",
        "bloodmnist", "dermamnist", "pneumoniamnist"]
SHORT = {"mnist": "MNIST", "fashion": "Fashion", "kmnist": "KMNIST", "emnist": "Letters", "svhn": "SVHN",
         "cifar10": "CIFAR-10", "organamnist": "Organs A", "organcmnist": "Organs C", "octmnist": "Retina",
         "bloodmnist": "Blood", "dermamnist": "Skin", "pneumoniamnist": "Pneumonia"}
# (id, name, family); the order the tables use
MODELS = [
    ("sparc-8", "SPARC-dev-8", "SPARC"), ("sparc-7", "SPARC-dev-7", "SPARC"), ("sparc-6", "SPARC-dev-6", "SPARC"),
    ("s8-static", "SPARC-dev-8 frozen (no physics, no rewiring)", "Spiking"),
    ("snn-w2", "Standard spiking net, 121-36", "Spiking"),
    ("mlp-w2", "Dense, 121-36 (SPARC's shape)", "Neural"), ("mlp-128", "Dense, 784-128", "Neural"),
    ("logistic", "Logistic regression", "Neural"), ("svm-linear", "Linear SVM", "Neural"),
    ("cnn", "Small CNN (LeNet)", "Neural"), ("cnn-dw", "Tiny depthwise CNN", "Neural"),
    ("gru-rows", "GRU reading rows", "Neural"),
    ("knn", "5 nearest neighbours", "Classic"), ("forest", "Random forest", "Classic"),
    ("boosted", "Gradient-boosted trees", "Classic"),
]
NAME = {m: n for m, n, _ in MODELS}
FAMILY = {m: f for m, _, f in MODELS}
COLOR = {"SPARC": "#c92a2a", "Spiking": "#9775fa", "Neural": "#1c7ed6", "Classic": "#868e96"}


def latest(pattern):
    files = sorted(BENCH.glob(pattern))
    return json.loads(files[-1].read_text()) if files else None


def load():
    runs = {d: latest(f"*_benchmark_wide-{d}_run01.json") for d in SETS}
    sets = [d for d in SETS if runs[d]]
    models = [m for m, _, _ in MODELS if all(m in runs[d]["results"] for d in sets)]
    acc = {m: {} for m in models}
    for m in models:
        for d in sets:
            seeds = runs[d]["results"][m]
            a = [seeds[s]["accuracy"] for s in sorted(seeds)]
            acc[m][d] = {"seeds": a, "mean": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0,
                         "seconds": st.mean(seeds[s]["seconds"] for s in seeds),
                         "images": runs[d].get("images")}
    timing = latest("*_benchmark_wide-timing_run01.json")
    speed = {m: next(iter(timing["results"][m].values())) for m in models if timing and m in timing["results"]}
    return sets, models, acc, speed


def average(acc, m, sets):
    return st.mean(acc[m][d]["mean"] for d in sets)


def ranks(acc, models, sets):
    total = {m: 0.0 for m in models}
    for d in sets:
        for place, m in enumerate(sorted(models, key=lambda m: -acc[m][d]["mean"]), 1):
            total[m] += place
    return {m: total[m] / len(sets) for m in models}


def paired(acc, a, b, d):
    """Seed-by-seed difference a - b on one data set: mean, and whether it beats the seed noise (|t| past the 95%
    line for that many pairs)."""
    diffs = [x - y for x, y in zip(acc[a][d]["seeds"], acc[b][d]["seeds"])]
    mean = st.mean(diffs)
    sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
    t = mean / (sd / math.sqrt(len(diffs))) if sd > 0 else (math.inf if mean else 0.0)
    return mean, abs(t) > {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}.get(len(diffs), 2.0)


def versus(acc, a, b, sets):
    """Data sets where a is clearly better, clearly worse, or level with b; and the average difference."""
    better = worse = 0
    for d in sets:
        mean, clear = paired(acc, a, b, d)
        better += clear and mean > 0
        worse += clear and mean < 0
    return better, worse, len(sets) - better - worse, average(acc, a, sets) - average(acc, b, sets)


def pct(v):
    return f"{100 * v:.1f}"


def fmt_ms(v):
    return "–" if v is None else f"{v:.4f}" if v < 0.01 else f"{v:.3f}" if v < 1 else f"{v:.2f}"


def fmt_n(v):
    return "–" if v is None else f"{v:,.0f}"


def times(v, base):
    if v is None or not base:
        return "–"
    r = v / base
    return f"{r:.2g}×" if r < 10 else f"{r:,.0f}×"


def findings(sets, models, acc, speed):
    rk = ranks(acc, models, sets)
    order = sorted(models, key=lambda m: -average(acc, m, sets))
    out = []
    place = order.index("sparc-8") + 1
    out.append(f"SPARC-dev-8 averages {pct(average(acc, 'sparc-8', sets))}% over {len(sets)} data sets: "
               f"{place} of {len(models)} models (average place on a data set {rk['sparc-8']:.1f}). "
               f"Best overall: {NAME[order[0]]}, {pct(average(acc, order[0], sets))}%.")
    for other in ("sparc-7", "sparc-6"):
        if other in models:
            b, w, level, gap = versus(acc, "sparc-8", other, sets)
            out.append(f"SPARC-dev-8 vs {NAME[other]}: {gap * 100:+.2f} points on average; clearly better on {b}, "
                       f"clearly worse on {w}, level (inside seed noise) on {level}.")
    for other, why in (("snn-w2", "the standard spiking net of the same shape"),
                       ("s8-static", "the same neurons frozen (what movement and rewiring add)"),
                       ("mlp-w2", "an ordinary dense net of the same shape")):
        if other in models:
            b, w, level, gap = versus(acc, "sparc-8", other, sets)
            out.append(f"Against {why}: {gap * 100:+.2f} points; SPARC-dev-8 clearly better on {b} data sets, "
                       f"clearly worse on {w}, level on {level}.")
    spiking = [m for m in models if FAMILY[m] in ("SPARC", "Spiking")]
    best_spiking = max(spiking, key=lambda m: average(acc, m, sets))
    out.append(f"Best spiking model: {NAME[best_spiking]}.")
    if "sparc-8" in speed and "mlp-w2" in speed:
        s8, mlp = speed["sparc-8"], speed["mlp-w2"]
        out.append(f"Speed (MNIST, each alone): SPARC-dev-8 trains in {s8['seconds']:.1f} s, the dense net of its "
                   f"shape in {mlp['seconds']:.1f} s ({s8['seconds'] / mlp['seconds']:.1f}× longer); it predicts in "
                   f"{fmt_ms(s8.get('predict_ms_per_image'))} ms per image against "
                   f"{fmt_ms(mlp.get('predict_ms_per_image'))} ms.")
    return out


def bar_chart(sets, models, acc):
    rows = sorted(models, key=lambda m: -average(acc, m, sets))
    w, row_h, left = 680, 22, 300
    lo = math.floor(min(average(acc, m, sets) for m in rows) * 20) / 20 - 0.05
    hi = max(average(acc, m, sets) for m in rows)
    x = lambda v: left + (w - left - 60) * (v - lo) / (hi - lo)
    h = 20 + row_h * len(rows)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial" font-size="12">']
    for i, m in enumerate(rows):
        y = 10 + i * row_h
        v = average(acc, m, sets)
        bold = ' font-weight="bold"' if m == "sparc-8" else ""
        out.append(f'<text x="{left - 8}" y="{y + 14}" text-anchor="end"{bold}>{NAME[m]}</text>'
                   f'<rect x="{left}" y="{y + 3}" width="{x(v) - left:.1f}" height="{row_h - 6}" fill="{COLOR[FAMILY[m]]}" rx="2"/>'
                   f'<text x="{x(v) + 6:.1f}" y="{y + 14}"{bold}>{pct(v)}%</text>')
    out.append("</svg>")
    return "".join(out)


def scatter(sets, models, acc, speed):
    pts = [(m, speed[m]["seconds"], average(acc, m, sets)) for m in models if m in speed and speed[m]["seconds"] > 0]
    if not pts:
        return ""
    w, h, left, bottom = 680, 360, 60, 40
    tmin = math.log10(min(t for _, t, _ in pts)) - 0.2
    tmax = math.log10(max(t for _, t, _ in pts)) + 0.2
    lo, hi = min(a for *_, a in pts) - 0.02, max(a for *_, a in pts) + 0.02
    x = lambda t: left + (w - left - 20) * (math.log10(t) - tmin) / (tmax - tmin)
    y = lambda a: h - bottom - (h - bottom - 20) * (a - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial" font-size="11">',
           f'<line x1="{left}" y1="{h - bottom}" x2="{w - 20}" y2="{h - bottom}" stroke="#adb5bd"/>',
           f'<line x1="{left}" y1="20" x2="{left}" y2="{h - bottom}" stroke="#adb5bd"/>',
           f'<text x="{(w + left) / 2}" y="{h - 8}" text-anchor="middle">training time, MNIST, 3 epochs (seconds, log scale)</text>',
           f'<text x="14" y="{(h - bottom) / 2}" transform="rotate(-90 14 {(h - bottom) / 2})" text-anchor="middle">average accuracy, 12 data sets</text>']
    for p in range(math.ceil(tmin), math.floor(tmax) + 1):
        out.append(f'<text x="{x(10 ** p):.1f}" y="{h - bottom + 14}" text-anchor="middle">{10 ** p:g}</text>')
    for m, t, a in pts:
        bold = ' font-weight="bold"' if FAMILY[m] == "SPARC" else ""
        out.append(f'<circle cx="{x(t):.1f}" cy="{y(a):.1f}" r="5" fill="{COLOR[FAMILY[m]]}"/>'
                   f'<text x="{x(t) + 7:.1f}" y="{y(a) + 4:.1f}"{bold}>{NAME[m].split(" (")[0]}</text>')
    out.append("</svg>")
    return "".join(out)


def accuracy_rows(sets, models, acc):
    rk = ranks(acc, models, sets)
    best = {d: max(acc[m][d]["mean"] for m in models) for d in sets}
    rows = []
    for m in sorted(models, key=lambda m: -average(acc, m, sets)):
        cells = []
        for d in sets:
            v = acc[m][d]["mean"]
            cell = pct(v)
            cells.append(f"<b>{cell}</b>" if v == best[d] else cell)
        rows.append((m, cells, pct(average(acc, m, sets)), f"{rk[m]:.1f}"))
    return rows


def version_rows(sets, acc):
    rows = []
    for d in sets:
        r = [SHORT[d]] + [f"{pct(acc[m][d]['mean'])} ±{pct(acc[m][d]['sd'])}" for m in ("sparc-8", "sparc-7", "sparc-6")]
        for other in ("sparc-7", "sparc-6"):
            mean, clear = paired(acc, "sparc-8", other, d)
            r.append(f"{mean * 100:+.1f}" + (" ✓" if clear and mean > 0 else " ✗" if clear else ""))
        rows.append(r)
    return rows


# looks per image: a spiking net simulates every image for this many 1 ms ticks (one full pass of its network each);
# the other models look once. Recorded with the run when it was; these are the settings the older runs used
TICKS = {"sparc-6": 60, "sparc-7": 30, "sparc-8": 30, "sparc-9": 30, "s8-static": 30, "snn-w2": 30}


def ticks_of(m, s):
    return s.get("ticks") or TICKS.get(m, 1)


def per_tick(v, m, s):
    return None if v is None else v / ticks_of(m, s)


def speed_rows(models, speed):
    base = speed.get("sparc-8", {})
    rows = []
    for m in models:
        s = speed.get(m)
        if not s:
            continue
        rows.append([NAME[m], f"{s['seconds']:.1f}", fmt_ms(s.get("ms_per_image")), fmt_ms(s.get("predict_ms_per_image")),
                     str(ticks_of(m, s)), fmt_ms(per_tick(s.get("ms_per_image"), m, s)),
                     fmt_ms(per_tick(s.get("predict_ms_per_image"), m, s)), fmt_n(s.get("neurons")), fmt_n(s.get("params")), fmt_n(s.get("ops")),
                     times(s["seconds"], base.get("seconds")), times(s.get("predict_ms_per_image"), base.get("predict_ms_per_image")),
                     times(s.get("params"), base.get("params")), times(s.get("ops"), base.get("ops"))])
    return rows


SPEED_HEAD = ["Model", "Training (s)", "ms per training image", "ms per prediction", "Looks per image",
              "Training ms per look", "Prediction ms per look", "Neurons", "Learned values",
              "Work per image", "Training vs dev-8", "Prediction vs dev-8", "Size vs dev-8", "Work vs dev-8"]
NOTES = [
    "Accuracy: held-out images never trained on (the last 2,000 of each set); 3 epochs; 3 seeds per model and set "
    "(seven data sets ran at once, one core each, to finish within the hour).",
    "Data sets with fewer than 42,000 images use all they have: Blood 17,092, Skin 10,015, Organs C 23,583, "
    "Pneumonia 5,856 (so 3,856 to learn from). Colour sets are turned grayscale; every image is 28 × 28.",
    "✓ / ✗: SPARC-dev-8 clearly better / worse than that version on that set (seed-by-seed, beyond the noise "
    "between seeds); no mark = level.",
    "Speed and size: MNIST, seed 1, each model alone. Every model gets 4 threads (SPARC's compiled ticks "
    "use the 6 performance cores); k-nearest neighbours learns nothing (all its "
    "time is in predicting). Gradient boosting is deterministic, so one fit serves every seed.",
    "Looks per image: a spiking net runs its whole network once per 1 ms tick, 30 (or 60) times per image; every "
    "other model looks once. Per look = the time divided by that, the cost of one pass of the network.",
    "Work per image: multiply-adds for ordinary nets; for SPARC, synaptic operations (each spike times the "
    "connections it travels down) plus the image's input weights; for k-nearest neighbours the distance sums; for "
    "trees, the comparisons down every tree. Learned values for trees = tree nodes; for k-nearest neighbours, the "
    "stored training pixels.",
]


def build_html(sets, models, acc, speed):
    css = """body{font-family:Helvetica,Arial,sans-serif;color:#212529;margin:28px;font-size:12px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 8px;border-bottom:1px solid #dee2e6;padding-bottom:4px}
table{border-collapse:collapse;width:100%;margin:6px 0;font-size:10.5px}th,td{border-bottom:1px solid #e9ecef;padding:3px 5px;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#f1f3f5}tr.sparc td{background:#fff5f5}
.sub{color:#868e96}ul{padding-left:18px}li{margin:3px 0}.key span{display:inline-block;width:10px;height:10px;margin:0 4px 0 12px;border-radius:2px}
section{page-break-inside:avoid}"""
    key = "".join(f'<span style="background:{c}"></span>{f}' for f, c in COLOR.items())
    acc_table = (f"<table><tr><th>Model</th>{''.join(f'<th>{SHORT[d]}</th>' for d in sets)}<th>Average</th><th>Avg place</th></tr>"
                 + "".join(f'<tr class="{"sparc" if FAMILY[m] == "SPARC" else ""}"><td>{NAME[m]}</td>{"".join(f"<td>{c}</td>" for c in cells)}'
                           f"<td><b>{avg}</b></td><td>{rk}</td></tr>" for m, cells, avg, rk in accuracy_rows(sets, models, acc))
                 + "</table>")
    ver = ""
    if all(m in models for m in ("sparc-8", "sparc-7", "sparc-6")):
        head = ["Data set", "SPARC-dev-8", "SPARC-dev-7", "SPARC-dev-6", "dev-8 − dev-7", "dev-8 − dev-6"]
        ver = (f"<table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>"
               + "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in r)}</tr>" for r in version_rows(sets, acc))
               + f"<tr><td><b>Average</b></td>{''.join(f'<td><b>{pct(average(acc, m, sets))}</b></td>' for m in ('sparc-8', 'sparc-7', 'sparc-6'))}"
               f"<td><b>{(average(acc, 'sparc-8', sets) - average(acc, 'sparc-7', sets)) * 100:+.2f}</b></td>"
               f"<td><b>{(average(acc, 'sparc-8', sets) - average(acc, 'sparc-6', sets)) * 100:+.2f}</b></td></tr></table>")
    spd = (f"<table><tr>{''.join(f'<th>{h}</th>' for h in SPEED_HEAD)}</tr>"
           + "".join(f"<tr class=\"{'sparc' if r[0].startswith('SPARC-dev-') and 'frozen' not in r[0] else ''}\">{''.join(f'<td>{c}</td>' for c in r)}</tr>"
                     for r in speed_rows(models, speed)) + "</table>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body>
<h1>SPARC-dev-8 against the standard models</h1>
<div class="sub">{len(models)} models · {len(sets)} data sets · {len(acc["sparc-8"][sets[0]]["seeds"])} seeds each · {datetime.now():%Y-%m-%d}</div>
<h2>Findings</h2><ul>{''.join(f'<li>{f}</li>' for f in findings(sets, models, acc, speed))}</ul>
<section><h2>Average accuracy over the {len(sets)} data sets</h2><div class="key">{key}</div>{bar_chart(sets, models, acc)}</section>
<section><h2>Accuracy on every data set (%, mean of 5 seeds; bold = best on that set)</h2>{acc_table}</section>
<section><h2>Is SPARC-dev-8 the best version? (mean ± spread between seeds)</h2>{ver}</section>
<section><h2>Speed and size (MNIST, each model alone)</h2>{spd}</section>
<section><h2>Accuracy against training time</h2>{scatter(sets, models, acc, speed)}</section>
<h2>How this was measured</h2><ul>{''.join(f'<li>{n}</li>' for n in NOTES)}</ul>
</body></html>"""


def markdown(sets, models, acc, speed):
    lines = ["# SPARC-dev-8 against the standard models", "", *[f"- {f}" for f in findings(sets, models, acc, speed)], "",
             "## Accuracy (%)", "", "| Model | " + " | ".join(SHORT[d] for d in sets) + " | Average | Avg place |",
             "|---" * (len(sets) + 3) + "|"]
    for m, cells, avg, rk in accuracy_rows(sets, models, acc):
        lines.append(f"| {NAME[m]} | " + " | ".join(c.replace("<b>", "**").replace("</b>", "**") for c in cells) + f" | **{avg}** | {rk} |")
    lines += ["", "## Speed and size (MNIST, each model alone)", "", "| " + " | ".join(SPEED_HEAD) + " |", "|---" * len(SPEED_HEAD) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in speed_rows(models, speed)]
    lines += ["", "## Notes", "", *[f"- {n}" for n in NOTES]]
    return "\n".join(lines) + "\n"


def main() -> None:
    sets, models, acc, speed = load()
    base = BENCH / f"{datetime.now():%Y-%m-%d_%H%M}_wide-comparison_{len(models)}-models-{len(sets)}-sets_run01"
    base.with_suffix(".md").write_text(markdown(sets, models, acc, speed))
    pdf = base.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "wide.html"
        page.write_text(build_html(sets, models, acc, speed))
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                        page.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    main()
