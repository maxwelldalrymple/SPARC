"""One report across several data sets: is SPARC better everywhere, or only tuned to handwritten digits?

python -m sparc.benchmark_suite LABEL a.json b.json ...   (one benchmark .json per data set, same models)
Writes results/benchmarks/<date_time>_benchmark-suite_<label>_run01.md and .pdf next to the single-data-set reports.
"""

import datetime
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .benchmark import OUT
from .benchmark_pdf import CHROME, COLORS, name
from .data import DATASETS

# each SPARC version against the textbook spiking net of the same shape: the comparison that decides the question
PAIRS = [("sparc-9", "snn-w2", "SPARC-dev-9 vs standard spiking net, 121-36"),
         ("sparc-8", "snn-w2", "SPARC-dev-8 vs standard spiking net, 121-36"),
         ("sparc-7", "snn-w2", "SPARC-dev-7 vs standard spiking net, 121-36"),
         ("sparc-6", "snn-w2", "SPARC-dev-6 vs standard spiking net, 121-36"),
         ("sparc-5", "snn-w2", "SPARC-dev-5 vs standard spiking net, 121-36"),
         ("sparc-4", "snn-w2", "SPARC-dev-4 vs standard spiking net, 121-36"),
         ("sparc-3", "snn-standard", "SPARC-dev-3 vs standard spiking net, old layout")]
ORDER = ["sparc-9", "sparc-8", "sparc-7", "s7-w20", "s7-b256", "s7-fast", "s7-b256-lr42", "s7-b256-lr6", "s7-fast-lr42", "s7-fast-lr6", "sparc-6", "s6-b128", "s6-w30", "s6-fast", "s6-r150", "s6-r90", "s6-pull", "s6-lateral", "s6-lat-pull", "s5-cap", "s5-dense", "s5-gain", "s5-gain5", "s5-gain4", "s5-gain3", "sparc-4", "sparc-3", "sparc-2", "snn-w2", "snn-standard", "mlp-w2", "mlp-layout", "logistic", "mlp-128", "cnn"]
SHORT = {"mnist": "MNIST", "fashion": "Fashion", "kmnist": "KMNIST", "organamnist": "Organs (CT)", "cifar10": "CIFAR-10",
         "emnist": "Letters", "svhn": "SVHN", "octmnist": "Retina (OCT)", "bloodmnist": "Blood", "dermamnist": "Skin",
         "organcmnist": "Organs (front)", "pneumoniamnist": "Pneumonia"}


def load(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    sets = [r.get("data", "mnist") for r in runs]
    models = [m for m in ORDER if all(m in r["summary"] for r in runs)]
    acc = {m: {d: r["summary"][m] for d, r in zip(sets, runs)} for m in models}
    return runs, sets, models, acc


def train_time(acc, m, sets):
    """A model's training time per run, averaged over the data sets (seconds), or None if not recorded."""
    t = [acc[m][d].get("seconds") for d in sets]
    return sum(t) / len(t) if all(v is not None for v in t) else None


def times_fair(runs):
    return all(r.get("timing", "each model alone") == "each model alone" for r in runs)


def ranks(sets, models, acc):
    """Average place (1 = best) of each model over the data sets."""
    total = {m: 0.0 for m in models}
    for d in sets:
        order = sorted(models, key=lambda m: -acc[m][d]["mean"])
        for place, m in enumerate(order, 1):
            total[m] += place
    return {m: total[m] / len(sets) for m in models}


def gap_chart(sets, acc):
    """Points SPARC is above (right) or below (left) its fair spiking peer on every data set."""
    rows = [(label, d, acc[a][d]["mean"] - acc[b][d]["mean"]) for a, b, label in PAIRS if a in acc and b in acc
            for d in sets]
    if not rows:
        return ""
    w, row_h, left = 640, 20, 250
    h = 30 + row_h * len(rows) + 10 * len(PAIRS)
    top = max(0.02, max(abs(g) for *_, g in rows))
    x = lambda v: left + (w - left - 20) * (v + top) / (2 * top)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial">',
           f'<line x1="{x(0)}" y1="14" x2="{x(0)}" y2="{h - 4}" stroke="#111827"/>',
           f'<text x="{x(-top)}" y="10" font-size="9" fill="#6b7280">spiking peer better</text>',
           f'<text x="{x(top)}" y="10" font-size="9" fill="#6b7280" text-anchor="end">SPARC better</text>']
    y, last = 24, None
    for label, d, g in rows:
        if label != last:
            out.append(f'<text x="0" y="{y + 12}" font-size="10" font-weight="700">{html.escape(label)}</text>')
            y, last = y + 16, label
        out.append(f'<text x="{left - 8}" y="{y + 12}" font-size="10" text-anchor="end">{SHORT.get(d, d)}</text>')
        x0, x1 = sorted((x(0), x(g)))
        out.append(f'<rect x="{x0}" y="{y + 3}" width="{max(x1 - x0, 1)}" height="12" rx="2" '
                   f'fill="{"#c92a2a" if g >= 0 else "#868e96"}"/>')
        out.append(f'<text x="{x(g) + (4 if g >= 0 else -4)}" y="{y + 13}" font-size="9" '
                   f'text-anchor="{"start" if g >= 0 else "end"}">{g * 100:+.1f}</text>')
        y += row_h
    out.append("</svg>")
    return "".join(out)


def findings(sets, models, acc, place):
    out = []
    for a, b, label in PAIRS:
        if a in acc and b in acc:
            gaps = [acc[a][d]["mean"] - acc[b][d]["mean"] for d in sets]
            wins = sum(g > 0 for g in gaps)
            out.append(f"{name(a, a)} beats its fair peer (the standard spiking net of the same shape) on {wins} of "
                       f"{len(sets)} data sets, by {sum(gaps) / len(gaps) * 100:+.1f} points on average "
                       f"(from {min(gaps) * 100:+.1f} to {max(gaps) * 100:+.1f}).")
    if "sparc-4" in acc and "sparc-3" in acc:
        gains = [acc["sparc-4"][d]["mean"] - acc["sparc-3"][d]["mean"] for d in sets]
        out.append(f"The wide layout (SPARC-dev-4 over SPARC-dev-3) changes accuracy by {sum(gains) / len(gains) * 100:+.1f} "
                   f"points on average, and helps on {sum(g > 0 for g in gains)} of {len(sets)} data sets.")
    spiking = [m for m in models if m.startswith(("sparc", "snn", "s2-", "s5-", "l4-"))]  # variants count too
    if spiking:
        best = min(spiking, key=lambda m: place[m])
        out.append(f"Best spiking model overall: {name(best, best)} (average place {place[best]:.1f} of {len(models)}).")
    return out


def build(label, runs, sets, models, acc):
    place = ranks(sets, models, acc)
    head = "".join(f'<th class="num">{SHORT.get(d, d)}</th>' for d in sets)
    body = []
    ref = train_time(acc, models[0], sets) if models else None  # speed-ups against the first row
    for m in models:
        cells = "".join(f'<td class="num"><b>{acc[m][d]["mean"] * 100:.1f}%</b> <span class="sd">±{acc[m][d]["sd"] * 100:.1f}</span></td>'
                        for d in sets)
        mean = sum(acc[m][d]["mean"] for d in sets) / len(sets)
        cls = ' class="sparc"' if m.startswith("sparc") else ""
        t = train_time(acc, m, sets)
        timing = (f'<td class="num">{t:.1f} s</td><td class="num">{ref / t:.1f}x</td>' if t and ref
                  else '<td class="num">–</td><td class="num">–</td>')
        body.append(f'<tr{cls}><td class="model"><i style="background:{COLORS.get(m, "#9aa3b2")}"></i>'
                    f'{html.escape(name(m, m))}</td>{cells}<td class="num"><b>{mean * 100:.1f}%</b></td>'
                    f'<td class="num">{place[m]:.1f}</td>{timing}</tr>')
    sets_list = "".join(f"<li><b>{SHORT.get(d, d)}</b>: {html.escape(DATASETS.get(d, d))}</li>" for d in sets)
    r0 = runs[0]
    facts = (f"{len(r0['seeds'])} seeds, {r0['epochs']} epochs, batch {r0['batch']}, "
             f"42,000 images per data set ({r0['holdout']:,} held out), {r0['threads']} CPU threads")
    notes = "".join(f"<li>{html.escape(f)}</li>" for f in findings(sets, models, acc, place))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(label)} across data sets</title><style>
@page {{ size: A4 landscape; margin: 12mm 14mm; }}
body {{ font-family: Helvetica, Arial, sans-serif; color: #111827; font-size: 10pt; line-height: 1.45; margin: 0; }}
h1 {{ font-size: 19pt; margin: 0 0 2px; }} .sub {{ color: #6b7280; margin-bottom: 10px; }}
h2 {{ font-size: 12.5pt; margin: 16px 0 6px; border-bottom: 2px solid #111827; padding-bottom: 3px; }}
h2, table, svg {{ break-inside: avoid; }}
.box {{ background: #f4f6f9; border-left: 4px solid #c92a2a; padding: 8px 14px; border-radius: 4px; }}
.box ul {{ margin: 0; padding-left: 18px; }} .box li {{ margin: 3px 0; }}
table {{ width: 100%; border-collapse: collapse; font-size: 9pt; }}
th {{ text-align: left; color: #6b7280; font-weight: 600; border-bottom: 1px solid #d1d5db; padding: 5px 6px; }}
td {{ border-bottom: 1px solid #eceef2; padding: 4px 6px; }}
.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }} th.num {{ text-align: right; }}
.sd {{ color: #9ca3af; font-size: 8pt; }} tr.sparc td {{ background: #fff1f1; }}
.model {{ white-space: nowrap; }} .model i {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 6px; }}
.caption {{ color: #6b7280; font-size: 8.5pt; margin-top: 3px; }} ul.sets {{ margin: 4px 0; padding-left: 18px; }}
</style></head><body>
<h1>{html.escape(label)}: the same models on {len(sets)} data sets</h1>
<div class="sub">Held-out accuracy · {facts} · each model trained alone</div>
<div class="box"><ul>{notes}</ul></div>
<h2>Accuracy on every data set</h2>
<table><tr><th>Model</th>{head}<th class="num">Average</th><th class="num">Avg place</th><th class="num">Training time</th><th class="num">Speed</th></tr>{"".join(body)}</table>
<p class="caption">Mean of the seeds ± their spread. Avg place: 1 = the most accurate model on a data set, averaged over all of them.
Training time: seconds to train one run, averaged over the data sets; Speed: how many times faster than the first row.
{"Each run was timed alone." if times_fair(runs) else "Some runs trained side by side, so their times are not comparable; speed tests time each run alone."}</p>
<h2>SPARC against the standard spiking net of the same shape</h2>
{gap_chart(sets, acc)}
<p class="caption">Points of held-out accuracy SPARC is above (red, right) or below (grey, left) the textbook spiking net
with the same neurons: every connection, no space, no physics. This is the fair competition.</p>
<h2>The data sets</h2><ul class="sets">{sets_list}</ul>
<p class="caption">All are 28 x 28 grayscale, so every model keeps exactly its shape; each uses the same 42,000-image draw.
Single-data-set reports: {", ".join(html.escape(Path(r.get("_path", "")).name) for r in runs)}.</p>
</body></html>"""


def markdown(label, sets, models, acc):
    place = ranks(sets, models, acc)
    lines = [f"# {label}: the same models on {len(sets)} data sets", "",
             *[f"- {f}" for f in findings(sets, models, acc, place)], "",
             "| Model | " + " | ".join(SHORT.get(d, d) for d in sets) + " | Average | Avg place | Training time | Speed |",
             "|---|" + "---|" * (len(sets) + 4)]
    ref = train_time(acc, models[0], sets) if models else None
    for m in models:
        mean = sum(acc[m][d]["mean"] for d in sets) / len(sets)
        t = train_time(acc, m, sets)
        timing = f"{t:.1f} s | {ref / t:.1f}x" if t and ref else "– | –"
        lines.append(f"| {name(m, m)} | " + " | ".join(f"{acc[m][d]['mean'] * 100:.1f}% ±{acc[m][d]['sd'] * 100:.1f}"
                                                         for d in sets) + f" | {mean * 100:.1f}% | {place[m]:.1f} | {timing} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    label, paths = sys.argv[1], sys.argv[2:]
    runs, sets, models, acc = load(paths)
    for r, p in zip(runs, paths):
        r["_path"] = p
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    slug = label.lower().replace(" ", "-").replace(".", "")  # a dot would be read as the file suffix
    n = 1
    while (OUT / f"{stamp}_benchmark-suite_{slug}_run{n:02d}.md").exists():
        n += 1
    base = OUT / f"{stamp}_benchmark-suite_{slug}_run{n:02d}"
    base.with_suffix(".md").write_text(markdown(label, sets, models, acc))
    pdf = base.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "suite.html"
        page.write_text(build(label, runs, sets, models, acc))
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    main()
