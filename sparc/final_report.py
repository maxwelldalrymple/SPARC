"""The final benchmark's report: SPARC-dev-10 against the standard models on the official test sets.

    python -m sparc.final_report      (reads results/final/<data>/<model>_seed<n>.json and results/final/timing.json)

Writes results/benchmarks/<date_time>_final-benchmark_sparc-dev-10_run01.md and .pdf.
"""

import json
import math
import statistics as st
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from .benchmark_pdf import CHROME
from .final import CAP, MODELS, NAME, FAMILY, OUT, PATIENCE, PLATEAU, SETS, SHORT

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "results" / "benchmarks"
ORDER = ["mnist", "fashion", "kmnist", "emnist", "svhn", "cifar10", "organamnist", "organcmnist", "octmnist",
         "bloodmnist", "dermamnist", "pneumoniamnist"]
COLOR = {"SPARC": "#c92a2a", "Spiking": "#9775fa", "Neural": "#1c7ed6", "Classic": "#868e96"}
T_CRIT = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}


def load():
    res = {}
    for m, *_ in MODELS:
        for d in ORDER:
            for f in sorted((OUT / d).glob(f"{m}_seed*.json")) if (OUT / d).exists() else []:
                seed = int(f.stem.split("seed")[1])
                res.setdefault(m, {}).setdefault(d, {})[seed] = json.loads(f.read_text())
    timing_path = OUT / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    return res, timing


def acc_of(res, m, d):
    runs = res.get(m, {}).get(d, {})
    return [runs[s]["accuracy"] for s in sorted(runs)]


def complete_sets(res, models):
    return [d for d in ORDER if all(acc_of(res, m, d) for m in models)]


def mean(v):
    return st.mean(v) if v else float("nan")


def average(res, m, sets):
    return mean([mean(acc_of(res, m, d)) for d in sets])


def ranks(res, models, sets):
    total = {m: 0.0 for m in models}
    for d in sets:
        for place, m in enumerate(sorted(models, key=lambda m: -mean(acc_of(res, m, d))), 1):
            total[m] += place
    return {m: total[m] / len(sets) for m in models}


def clear_diff(res, a, b, d):
    """a - b on one data set, and whether it beats the noise between seeds (seed-paired t-test where both have
    the same seeds, else: the gap is bigger than both spreads together)."""
    x, y = acc_of(res, a, d), acc_of(res, b, d)
    gap = mean(x) - mean(y)
    n = min(len(x), len(y))
    if n >= 2:
        diffs = [p - q for p, q in zip(x[:n], y[:n])]
        sd = st.stdev(diffs)
        t = gap / (sd / math.sqrt(n)) if sd > 0 else (math.inf if gap else 0.0)
        return gap, abs(t) > T_CRIT.get(n, 2.0)
    # one of them has a single run (a deterministic model): clear only if the gap is over twice the other's spread
    other = x if len(x) > 1 else y if len(y) > 1 else None
    return gap, other is not None and abs(gap) > 2 * st.stdev(other)


def versus(res, a, b, sets):
    better = worse = 0
    for d in sets:
        gap, clear = clear_diff(res, a, b, d)
        better += clear and gap > 0
        worse += clear and gap < 0
    return better, worse, len(sets) - better - worse, average(res, a, sets) - average(res, b, sets)


def pct(v):
    return "–" if v != v else f"{100 * v:.1f}"


def fmt_ms(v):
    return "–" if v is None else f"{v:.4f}" if v < 0.01 else f"{v:.3f}" if v < 1 else f"{v:.2f}"


def fmt_n(v):
    return "–" if v is None else f"{v:,.0f}"


def times(v, base):
    if v is None or not base:
        return "–"
    r = v / base
    return f"{r:.2g}×" if r < 10 else f"{r:,.0f}×"


def findings(res, models, sets, timing):
    out = []
    if "sparc-10" not in models or not sets:
        return ["Not enough finished runs for findings."]
    order = sorted(models, key=lambda m: -average(res, m, sets))
    rk = ranks(res, models, sets)
    out.append(f"SPARC-dev-10 averages {pct(average(res, 'sparc-10', sets))}% on the official test images of {len(sets)} data "
               f"sets: placed {order.index('sparc-10') + 1} of {len(models)} models (average place {rk['sparc-10']:.1f}). Best "
               f"overall: {NAME[order[0]]}, {pct(average(res, order[0], sets))}%.")
    for other, why in (("mlp-w2", "the ordinary dense net of the same shape (121-36, the same neurons)"),
                       ("snn-w2", "the standard spiking net of the same shape"),
                       ("sparc-10-frozen", "SPARC-dev-10 with its neurons frozen in place (what movement and rewiring add)"),
                       ("cnn", "the small convolutional net"), ("boosted", "gradient-boosted trees")):
        if other in models:
            b, w, level, gap = versus(res, "sparc-10", other, sets)
            out.append(f"Against {why}: {gap * 100:+.2f} points on average; SPARC-dev-10 clearly better on {b} data sets, "
                       f"clearly worse on {w}, level (inside the noise between seeds) on {level}.")
    spiking = [m for m in models if FAMILY[m] in ("SPARC", "Spiking")]
    out.append(f"Best spiking model: {NAME[max(spiking, key=lambda m: average(res, m, sets))]}.")
    if "sparc-10" in timing and "mlp-w2" in timing:
        s, d = timing["sparc-10"], timing["mlp-w2"]
        out.append(f"Speed (MNIST, each model alone, trained until it stopped improving): SPARC-dev-10 trained {s['epochs']} "
                   f"epochs in {s['seconds']:.1f} s, the dense net of its shape {d['epochs']} epochs in {d['seconds']:.1f} s; "
                   f"per training image {s['ms_per_image']:.3f} vs {d['ms_per_image']:.3f} ms "
                   f"({s['ms_per_image'] / d['ms_per_image']:.1f}×), per look (SPARC looks at each image {s['ticks']} times, "
                   f"once per 1 ms tick) {s['ms_per_image'] / s['ticks']:.4f} ms.")
    return out


def accuracy_rows(res, models, sets):
    rk = ranks(res, models, sets)
    best = {d: max(mean(acc_of(res, m, d)) for m in models) for d in sets}
    rows = []
    for m in sorted(models, key=lambda m: -average(res, m, sets)):
        cells = []
        for d in sets:
            v = mean(acc_of(res, m, d))
            cells.append(f"<b>{pct(v)}</b>" if v == best[d] else pct(v))
        rows.append((m, cells, pct(average(res, m, sets)), f"{rk[m]:.1f}"))
    return rows


def peer_rows(res, sets):
    rows = []
    for d in sets:
        r = [SHORT[d]] + [f"{pct(mean(acc_of(res, m, d)))}" + (f" ±{pct(st.stdev(acc_of(res, m, d)))}" if len(acc_of(res, m, d)) > 1 else "")
                          for m in ("sparc-10", "mlp-w2", "snn-w2", "sparc-10-frozen")]
        for other in ("mlp-w2", "snn-w2", "sparc-10-frozen"):
            gap, clear = clear_diff(res, "sparc-10", other, d)
            r.append(f"{gap * 100:+.1f}" + (" ✓" if clear and gap > 0 else " ✗" if clear else ""))
        rows.append(r)
    return rows


SPEED_HEAD = ["Model", "Epochs", "Training (s)", "ms per training image", "Looks per image", "ms per look",
              "ms per prediction", "Neurons", "Learned values", "Work per image", "Training vs SPARC-dev-10",
              "Per image vs SPARC-dev-10", "Prediction vs SPARC-dev-10"]


def speed_rows(models, timing):
    base = timing.get("sparc-10", {})
    rows = []
    for m in models:
        s = timing.get(m)
        if not s:
            continue
        ticks = s.get("ticks") or 1
        rows.append([NAME[m], str(s["epochs"]), f"{s['seconds']:.1f}", fmt_ms(s["ms_per_image"]), str(ticks),
                     fmt_ms(s["ms_per_image"] / ticks), fmt_ms(s["predict_ms_per_image"]), fmt_n(s.get("neurons")),
                     fmt_n(s.get("params")), fmt_n(s.get("ops")), times(s["seconds"], base.get("seconds")),
                     times(s["ms_per_image"], base.get("ms_per_image")),
                     times(s["predict_ms_per_image"], base.get("predict_ms_per_image"))])
    return rows


def side_by_side_rows(res, models, sets):
    """Training time per image from the main runs (seven at a time, one core each), the median over data sets."""
    rows = []
    for m in models:
        per = [st.median(r["ms_per_image"] for r in res[m][d].values()) for d in sets if res.get(m, {}).get(d)]
        ep = [st.median(r["epochs"] for r in res[m][d].values()) for d in sets if res.get(m, {}).get(d)]
        pred = [st.median(r["predict_ms_per_image"] for r in res[m][d].values()) for d in sets if res.get(m, {}).get(d)]
        rows.append([NAME[m], f"{st.median(ep):.0f}", fmt_ms(st.median(per)), fmt_ms(st.median(pred))])
    return rows


def missing(res):
    out = []
    for m, _, _, seeds in MODELS:
        for d in ORDER:
            have = len(res.get(m, {}).get(d, {}))
            if have < seeds:
                out.append(f"{NAME[m]} on {SHORT[d]}: {have} of {seeds} seeds")
    return out


def bar_chart(res, models, sets):
    rows = sorted(models, key=lambda m: -average(res, m, sets))
    w, row_h, left = 680, 22, 300
    vals = [average(res, m, sets) for m in rows]
    lo, hi = math.floor(min(vals) * 20) / 20 - 0.05, max(vals)
    x = lambda v: left + (w - left - 60) * (v - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {20 + row_h * len(rows)}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial" font-size="12">']
    for i, m in enumerate(rows):
        y, v = 10 + i * row_h, average(res, m, sets)
        bold = ' font-weight="bold"' if m == "sparc-10" else ""
        out.append(f'<text x="{left - 8}" y="{y + 14}" text-anchor="end"{bold}>{NAME[m]}</text>'
                   f'<rect x="{left}" y="{y + 3}" width="{max(x(v) - left, 1):.1f}" height="{row_h - 6}" fill="{COLOR[FAMILY[m]]}" rx="2"/>'
                   f'<text x="{x(v) + 6:.1f}" y="{y + 14}"{bold}>{pct(v)}%</text>')
    return "".join(out) + "</svg>"


def scatter(res, models, sets, timing):
    pts = [(m, timing[m]["seconds"], average(res, m, sets)) for m in models if m in timing and timing[m]["seconds"] > 0]
    if len(pts) < 2:
        return ""
    w, h, left, bottom = 680, 360, 60, 40
    tmin, tmax = math.log10(min(t for _, t, _ in pts)) - 0.2, math.log10(max(t for _, t, _ in pts)) + 0.2
    lo, hi = min(a for *_, a in pts) - 0.02, max(a for *_, a in pts) + 0.02
    x = lambda t: left + (w - left - 20) * (math.log10(t) - tmin) / (tmax - tmin)
    y = lambda a: h - bottom - (h - bottom - 20) * (a - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial" font-size="11">',
           f'<line x1="{left}" y1="{h - bottom}" x2="{w - 20}" y2="{h - bottom}" stroke="#adb5bd"/>',
           f'<line x1="{left}" y1="20" x2="{left}" y2="{h - bottom}" stroke="#adb5bd"/>',
           f'<text x="{(w + left) / 2}" y="{h - 8}" text-anchor="middle">training time until it stopped improving, MNIST (seconds, log scale)</text>',
           f'<text x="14" y="{(h - bottom) / 2}" transform="rotate(-90 14 {(h - bottom) / 2})" text-anchor="middle">average test accuracy</text>']
    for p in range(math.ceil(tmin), math.floor(tmax) + 1):
        out.append(f'<text x="{x(10 ** p):.1f}" y="{h - bottom + 14}" text-anchor="middle">{10 ** p:g}</text>')
    for m, t, a in pts:
        bold = ' font-weight="bold"' if FAMILY[m] == "SPARC" else ""
        out.append(f'<circle cx="{x(t):.1f}" cy="{y(a):.1f}" r="5" fill="{COLOR[FAMILY[m]]}"/>'
                   f'<text x="{x(t) + 7:.1f}" y="{y(a) + 4:.1f}"{bold}>{NAME[m].split(" (")[0]}</text>')
    return "".join(out) + "</svg>"


def notes(res, timing):
    n = [f"Every model that learns in epochs: the data set's official training split (validation images set aside), "
         f"the validation score checked after every epoch, the learning rate halved after {PLATEAU} epochs without a "
         f"better score, training stopped after {PATIENCE} (at most {CAP} epochs), and the best version scored once on "
         f"the official test images. Validation: MedMNIST's own validation split; for the others the last 5,000 of "
         f"a fixed shuffle of the training split. Neural nets: Adam 0.001, batches of 64. SPARC-dev-10: its own settings "
         f"(batches of 256, rate 0.006), the same stopping rule instead of its 9-epoch cooling schedule.",
         "Random forest: 100 trees. Gradient boosting: up to 100 rounds, stopping when its own validation share (10% "
         "of the training images) stops improving; deterministic, one fit. Nearest neighbours: nothing to learn, "
         "one run. Seeds: 3 per model and data set (CNN and GRU: 2, to fit the time).",
         "Test sets: MNIST, Fashion, KMNIST, Letters (EMNIST letters), SVHN, CIFAR-10 and the MedMNIST sets' official "
         "test splits (MNIST: the original 60,000 / 10,000; the earlier runs used Kaggle's 42,000). Colour sets are "
         "grayscale; every image 28 × 28; every model sees the same inputs (pixels centred on the training mean).",
         "✓ / ✗: SPARC-dev-10 clearly better / worse on that data set (seed by seed, beyond the noise between seeds).",
         "Speed table: MNIST, seed 1, each model alone with 4 threads (SPARC's compiled ticks use the 6 performance "
         "cores), trained until it stopped improving. Looks per image: a spiking net runs its whole network once per "
         "1 ms tick; every other model looks once. Work per image: multiply-adds for ordinary nets; for spiking nets "
         "synaptic operations (each spike times its connections) plus the image's input weights; trees: comparisons "
         "down every tree; nearest neighbours: the distance sums. Learned values for trees = tree nodes; for nearest "
         "neighbours, the stored training pixels."]
    gone = missing(res)
    if gone:
        n.append("Missing (not finished in time or failed three times): " + "; ".join(gone) + ". Averages use only "
                 "the data sets every model finished.")
    if not timing:
        n.append("The each-model-alone timing pass did not run; speeds come from the side-by-side runs.")
    return n


def build_html(res, models, sets, timing):
    css = """body{font-family:Helvetica,Arial,sans-serif;color:#212529;margin:28px;font-size:12px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 8px;border-bottom:1px solid #dee2e6;padding-bottom:4px}
table{border-collapse:collapse;width:100%;margin:6px 0;font-size:10px}th,td{border-bottom:1px solid #e9ecef;padding:3px 4px;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#f1f3f5}tr.sparc td{background:#fff5f5}
.sub{color:#868e96}ul{padding-left:18px}li{margin:3px 0}.key span{display:inline-block;width:10px;height:10px;margin:0 4px 0 12px;border-radius:2px}
section{page-break-inside:avoid}"""
    key = "".join(f'<span style="background:{c}"></span>{f}' for f, c in COLOR.items())
    table = lambda head, rows, mark=None: (f"<table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>" + "".join(
        f'<tr class="{"sparc" if mark and mark(r) else ""}">{"".join(f"<td>{c}</td>" for c in r)}</tr>' for r in rows) + "</table>")
    acc_rows = [[NAME[m], *cells, f"<b>{avg}</b>", rk] for m, cells, avg, rk in accuracy_rows(res, models, sets)]
    peers = ""
    if all(m in models for m in ("sparc-10", "mlp-w2", "snn-w2", "sparc-10-frozen")):
        peers = table(["Data set", "SPARC-dev-10", "Dense 121-36", "Standard SNN", "SPARC-dev-10 frozen", "vs dense", "vs SNN", "vs frozen"],
                      peer_rows(res, sets))
    spd = table(SPEED_HEAD, speed_rows(models, timing), lambda r: r[0] == "SPARC-dev-10") if timing else ""
    sbs = table(["Model", "Epochs (median)", "ms per training image", "ms per prediction"], side_by_side_rows(res, models, sets),
                lambda r: r[0] == "SPARC-dev-10")
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body>
<h1>SPARC-dev-10: final benchmark</h1>
<div class="sub">{len(models)} models · {len(sets)} data sets · official test sets · every model trained until it stopped improving · {datetime.now():%Y-%m-%d}</div>
<h2>Findings</h2><ul>{''.join(f'<li>{f}</li>' for f in findings(res, models, sets, timing))}</ul>
<section><h2>Average test accuracy over the {len(sets)} data sets</h2><div class="key">{key}</div>{bar_chart(res, models, sets)}</section>
<section><h2>Test accuracy on every data set (%, mean over seeds; bold = best on that set)</h2>
{table(["Model", *[SHORT[d] for d in sets], "Average", "Avg place"], acc_rows, lambda r: r[0] == "SPARC-dev-10")}</section>
<section><h2>SPARC-dev-10 against its peers (same shape: 121 + 36 neurons)</h2>{peers}</section>
<section><h2>Speed and size (MNIST, each model alone, trained until it stopped improving)</h2>{spd}</section>
<section><h2>Accuracy against training time</h2>{scatter(res, models, sets, timing)}</section>
<section><h2>Speed in the main runs (seven at once, one core each; median over data sets)</h2>{sbs}</section>
<h2>How this was measured</h2><ul>{''.join(f'<li>{n}</li>' for n in notes(res, timing))}</ul>
</body></html>"""


def markdown(res, models, sets, timing):
    lines = ["# SPARC-dev-10: final benchmark", "", *[f"- {f}" for f in findings(res, models, sets, timing)], "",
             "## Test accuracy (%)", "", "| Model | " + " | ".join(SHORT[d] for d in sets) + " | Average | Avg place |",
             "|---" * (len(sets) + 3) + "|"]
    for m, cells, avg, rk in accuracy_rows(res, models, sets):
        lines.append(f"| {NAME[m]} | " + " | ".join(c.replace("<b>", "**").replace("</b>", "**") for c in cells) + f" | **{avg}** | {rk} |")
    if timing:
        lines += ["", "## Speed and size (MNIST, each model alone)", "", "| " + " | ".join(SPEED_HEAD) + " |", "|---" * len(SPEED_HEAD) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in speed_rows(models, timing)]
    lines += ["", "## Notes", "", *[f"- {n}" for n in notes(res, timing)]]
    return "\n".join(lines) + "\n"


def main() -> None:
    res, timing = load()
    models = [m for m, *_ in MODELS if m in res]
    sets = complete_sets(res, models)
    BENCH.mkdir(exist_ok=True)
    base = BENCH / f"{datetime.now():%Y-%m-%d_%H%M}_final-benchmark_sparc-dev-10_run01"
    base.with_suffix(".md").write_text(markdown(res, models, sets, timing))
    pdf = base.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "final.html"
        page.write_text(build_html(res, models, sets, timing))
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                        page.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    main()
