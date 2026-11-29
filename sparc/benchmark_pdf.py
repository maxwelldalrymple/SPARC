"""Turn a benchmark's raw numbers (.json) into a PDF report with charts, printed by headless Chrome.

    .venv/bin/python -m sparc.benchmark_pdf                      # the newest benchmark in results/benchmarks/
    .venv/bin/python -m sparc.benchmark_pdf results/benchmarks/<name>.json

Writes <name>.pdf next to the .json. No extra Python packages: the charts are drawn as SVG.
The report is grouped in tiers: peers (the fair competition: same kind and size), ablations (SPARC with parts
switched off) and references (the floor and the ceiling, not competitors).
"""

import html
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from .benchmark import DESCRIPTIONS, OUT, TIERS

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SPARC_COLOR = "#ff4d4f"
COLORS = {  # peers blue, SPARC and its ablations red (lighter = more switched off), references grey
    "mlp-layout": "#3d8bff", "snn-standard": "#7a5cff",
    "sparc": "#ff4d4f", "sparc-no-move": "#ff7b7d", "sparc-no-rewire": "#ff9f9f", "sparc-static": "#ffc2c3",
    "logistic": "#b6bcc8", "mlp-128": "#9aa3b2", "cnn": "#6b7280",
    "sparc-guided": "#12b886", "sparc-learned": "#f59f00", "sparc-settle": "#4dabf7", "sparc-2": "#0c8f68",
    "sparc-3": "#0b7285", "sparc-3-long": "#15aabf",
    "s2-gain": "#e8590c", "s2-voltage": "#ae3ec9", "s2-fast": "#1c7ed6", "s2-window": "#0ca678",
    "s2-nodale": "#868e96", "s2-dense": "#f08c00", "s2-reach": "#d6336c",
    "sparc-9": "#000000", "sparc-8": "#120000", "sparc-7": "#1f0000", "sparc-6": "#3d0000", "sparc-5": "#6b0000", "sparc-4": "#a51111", "sparc-3-w3": "#c92a2a", "sparc-3-w2": "#ff6b6b", "mlp-w3": "#1c7ed6", "mlp-w2": "#74c0fc", "snn-w3": "#5f3dc4", "snn-w2": "#9775fa",
}
TIER_NOTES = {
    "Peers": "the fair competition: the same kind and size of network, the same data",
    "Ablations": "SPARC with parts switched off, to show what each one costs or adds",
    "Candidates": "the newest versions: SPARC-dev-4 (the wide layout), SPARC-dev-3 (and with a 120 ms window), SPARC-dev-2",
    "Sweep": "SPARC-dev-2 plus one change each: the SPARC-dev-3 candidates",
    "Layouts": "the same neurons or fewer, rearranged so many more of them see the image; each with a dense twin",
    "Experiments": "SPARC-dev-2 candidates: the physics follows the learning signal instead of working against it",
    "References": "not competitors: the floor, and what four times the size or built-in image knowledge buys",
}


def name(model, label):
    if "experiment" in label.lower():  # an experiments run: the model being changed is still SPARC-dev-1
        label = "SPARC-dev-1"
    return {"sparc": label, "sparc-static": f"{label}, frozen", "sparc-no-move": f"{label}, no movement",
            "sparc-no-rewire": f"{label}, no rewiring", "snn-standard": "Standard spiking net",
            "mlp-layout": "Dense, SPARC layout", "mlp-128": "Dense 784-128-10", "cnn": "Small CNN",
            "logistic": "Logistic regression", "sparc-guided": "Guided rewiring", "sparc-learned": "Learned movement",
            "sparc-settle": "Critical period", "sparc-2": "SPARC-dev-2", "sparc-3": "SPARC-dev-3",
            "sparc-3-long": "SPARC-dev-3, 120 ms window",
            "sparc-9": "SPARC-dev-9", "sparc-8": "SPARC-dev-8", "sparc-7": "SPARC-dev-7", "sparc-6": "SPARC-dev-6", "sparc-5": "SPARC-dev-5",
            "s7-w20": "SPARC-dev-7, 20 ms per image", "s7-b256": "SPARC-dev-7, batch 256",
            "s7-fast": "SPARC-dev-7, 20 ms + batch 256",
            "s7-b256-lr42": "SPARC-dev-7, batch 256, rate 0.0042", "s7-b256-lr6": "SPARC-dev-7, batch 256, rate 0.006",
            "s7-fast-lr42": "SPARC-dev-7, 20 ms + batch 256, rate 0.0042", "s7-fast-lr6": "SPARC-dev-7, 20 ms + batch 256, rate 0.006", "s6-b128": "SPARC-dev-6, batch 128", "s6-w30": "SPARC-dev-6, 30 ms per image",
            "s6-fast": "SPARC-dev-6, batch 128 + 30 ms",
            "s6-r150": "SPARC-dev-6, personal space 150", "s6-r90": "SPARC-dev-6, personal space 90", "s6-pull": "SPARC-dev-6, half the connection pull kept",
            "s6-lateral": "SPARC-dev-6, connections within layers", "s6-lat-pull": "SPARC-dev-6, within-layer links + pull", "s5-gain": "SPARC-dev-5, gain 0.6", "s5-gain5": "SPARC-dev-5, gain 0.5", "s5-gain4": "SPARC-dev-5, gain 0.4 (= SPARC-dev-6)",
            "s5-gain3": "SPARC-dev-5, gain 0.3", "s5-cap": "SPARC-dev-5, 100 Hz cap", "s5-dense": "SPARC-dev-5, 50% connections", "sparc-4": "SPARC-dev-4", "snn-w2": "Standard spiking net, 121-36", "mlp-w2": "Dense, 121-36",
            "snn-w3": "Standard spiking net, 100-36-20", "mlp-w3": "Dense, 100-36-20",
            "sparc-3-w2": "SPARC-dev-3, 121-36", "sparc-3-w3": "SPARC-dev-3, 100-36-20",
            "s2-gain": "+ stronger firing", "s2-voltage": "+ voltage readout", "s2-fast": "+ faster conduction",
            "s2-window": "+ 120 ms window", "s2-nodale": "+ no Dale's law", "s2-dense": "+ denser start",
            "s2-reach": "+ cross-layer growth"}.get(model, model)


def tiers_of(data):
    """[(tier, [models])], in tier order, only models this benchmark has (older ones: one untitled group)."""
    summary = data["summary"]
    tiers = data.get("tiers") or TIERS
    groups = [(t, [m for m in ms if m in summary]) for t, ms in tiers.items()]
    groups = [(t, ms) for t, ms in groups if ms]
    rest = [m for m in summary if not any(m in ms for _, ms in groups)]
    return groups + ([("Other", rest)] if rest else [])


def axis_floor(summary, models):
    """Where the accuracy axis starts: 70%, or lower (in 10% steps) if a model scored below that."""
    low = min(min(summary[m]["per_seed"]) for m in models)
    return min(0.70, math.floor(low * 10) / 10)


def bar_chart(groups, summary, label):
    """Held-out accuracy per model, grouped by tier, with the spread over seeds (mean, sd, each seed a dot)."""
    lo, hi = axis_floor(summary, [m for _, ms in groups for m in ms]), 1.0
    w, row, head, left, right = 640, 30, 26, 170, 70
    h = sum(head + row * len(ms) for _, ms in groups) + 34
    x = lambda v: left + (max(v, lo) - lo) / (hi - lo) * (w - left - right)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial">']
    for t in range(round(lo * 100), 101, 5):
        out.append(f'<line x1="{x(t / 100)}" y1="4" x2="{x(t / 100)}" y2="{h - 24}" stroke="#e6e8ec"/>')
        out.append(f'<text x="{x(t / 100)}" y="{h - 8}" font-size="11" fill="#6b7280" text-anchor="middle">{t}%</text>')
    y = 4
    for tier, ms in groups:
        out.append(f'<text x="0" y="{y + 17}" font-size="11" font-weight="700" fill="#374151" letter-spacing="0.06em">'
                   f'{tier.upper()}</text>')
        y += head
        for m in ms:
            s = summary[m]
            bold = ' font-weight="700"' if m == "sparc" else ""
            out.append(f'<text x="{left - 10}" y="{y + 14}" font-size="12" fill="#111827" text-anchor="end"{bold}>'
                       f'{html.escape(name(m, label))}</text>')
            out.append(f'<rect x="{x(lo)}" y="{y}" width="{x(s["mean"]) - x(lo)}" height="18" rx="3" fill="{COLORS.get(m, "#9aa3b2")}"/>')
            a, b = x(s["mean"] - s["sd"]), x(s["mean"] + s["sd"])
            out.append(f'<line x1="{a}" y1="{y + 9}" x2="{b}" y2="{y + 9}" stroke="#111827" stroke-width="1.4"/>')
            for v in s["per_seed"]:
                out.append(f'<circle cx="{x(v)}" cy="{y + 9}" r="2.5" fill="#ffffff" stroke="#111827" stroke-width="1"/>')
            out.append(f'<text x="{b + 8}" y="{y + 14}" font-size="12" fill="#111827" font-weight="700">{s["mean"] * 100:.1f}%</text>')
            y += row
    out.append("</svg>")
    return "".join(out)


def epoch_chart(models, summary, label, epochs):
    """Held-out accuracy after each epoch, one line per model."""
    lo, hi = min(0.70, math.floor(min(min(summary[m]["per_epoch"]) for m in models) * 10) / 10), 1.0
    w, h, left, right, top, bottom = 640, 220, 46, 190, 10, 30
    x = lambda e: left + (e / max(epochs - 1, 1)) * (w - left - right)
    y = lambda v: top + (1 - (max(v, lo) - lo) / (hi - lo)) * (h - top - bottom)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial">']
    for t in range(round(lo * 100), 101, 5):
        out.append(f'<line x1="{left}" y1="{y(t / 100)}" x2="{w - right}" y2="{y(t / 100)}" stroke="#e6e8ec"/>')
        out.append(f'<text x="{left - 8}" y="{y(t / 100) + 4}" font-size="11" fill="#6b7280" text-anchor="end">{t}%</text>')
    for e in range(epochs):
        out.append(f'<text x="{x(e)}" y="{h - 8}" font-size="11" fill="#6b7280" text-anchor="middle">Epoch {e + 1}</text>')
    ends = []
    for m in models:
        pts = summary[m]["per_epoch"]
        c = COLORS.get(m, "#6b7280")
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="{3 if m == "sparc" else 2}" points="'
                   + " ".join(f"{x(e)},{y(v)}" for e, v in enumerate(pts)) + '"/>')
        out += [f'<circle cx="{x(e)}" cy="{y(v)}" r="3" fill="{c}"/>' for e, v in enumerate(pts)]
        ends.append([y(pts[-1]), m, c, pts[-1]])
    ends.sort()
    for k in range(1, len(ends)):  # end labels nudged apart so they don't overlap
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    for yy, m, c, v in ends:
        bold = ' font-weight="700"' if m == "sparc" else ""
        out.append(f'<text x="{w - right + 10}" y="{yy + 4}" font-size="11.5" fill="{c}"{bold}>'
                   f'{html.escape(name(m, label))} {v * 100:.1f}%</text>')
    out.append("</svg>")
    return "".join(out)


def scatter(models, summary, label, key, title):
    """Accuracy (up) against size or work (across, log scale): up and to the left is more efficient."""
    lo, hi = axis_floor(summary, models), 1.0
    w, h, left, right, top, bottom = 640, 230, 46, 40, 10, 40
    xs = [summary[m][key] for m in models]
    a, b = math.floor(math.log10(min(xs))), math.ceil(math.log10(max(xs)))
    b = max(b, a + 1)
    x = lambda v: left + (math.log10(v) - a) / (b - a) * (w - left - right)
    y = lambda v: top + (1 - (max(v, lo) - lo) / (hi - lo)) * (h - top - bottom)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial">']
    for t in range(round(lo * 100), 101, 10):
        out.append(f'<line x1="{left}" y1="{y(t / 100)}" x2="{w - right}" y2="{y(t / 100)}" stroke="#e6e8ec"/>')
        out.append(f'<text x="{left - 8}" y="{y(t / 100) + 4}" font-size="11" fill="#6b7280" text-anchor="end">{t}%</text>')
    for e in range(a, b + 1):
        out.append(f'<line x1="{x(10 ** e)}" y1="{top}" x2="{x(10 ** e)}" y2="{h - bottom}" stroke="#e6e8ec"/>')
        out.append(f'<text x="{x(10 ** e)}" y="{h - bottom + 15}" font-size="11" fill="#6b7280" text-anchor="middle">{10 ** e:,}</text>')
    out.append(f'<text x="{(left + w - right) / 2}" y="{h - 4}" font-size="11.5" fill="#374151" text-anchor="middle">{title}</text>')
    placed = []  # label boxes already drawn: try right, left, then lower / higher so labels don't overlap
    for m in models:
        c = COLORS.get(m, "#6b7280")
        cx, cy = x(summary[m][key]), y(summary[m]["mean"])
        out.append(f'<circle cx="{cx}" cy="{cy}" r="6" fill="{c}" stroke="#fff" stroke-width="1.5"/>')
        text = name(m, label)
        tw = len(text) * 6.2
        for dx, dy in ((10, 0), (-10, 0), (10, 14), (-10, 14), (10, -14), (-10, -14), (10, 28), (-10, 28)):
            x0 = cx + dx if dx > 0 else cx + dx - tw
            box = (x0, cy + dy - 9, x0 + tw, cy + dy + 5)
            if left <= box[0] and box[2] <= w - 2 and all(
                    box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3] for p in placed):
                break
        placed.append(box)
        bold = ' font-weight="700"' if m == "sparc" else ""
        out.append(f'<text x="{cx + dx}" y="{cy + dy + 4}" font-size="11" fill="{c}" '
                   f'text-anchor="{"start" if dx > 0 else "end"}"{bold}>{html.escape(text)}</text>')
    out.append("</svg>")
    return "".join(out)


def time_cell(s):
    return f"{s['ms_per_image']:.3f}" if "ms_per_image" in s else f"{s['seconds']:.0f} s"


def grouped_rows(groups, cells, columns):
    """Table rows with a heading row per tier."""
    out = []
    for tier, ms in groups:
        out.append(f'<tr class="tier"><td colspan="{columns}">{tier}<span> · {TIER_NOTES.get(tier, "")}</span></td></tr>')
        out += [f"<tr{' class=\"sparc\"' if m == 'sparc' else ''}>{cells(m)}</tr>" for m in ms]
    return "".join(out)


def findings(data, label):
    label = name("sparc", label)
    s = data["summary"]
    pct = lambda v: f"{v * 100:.1f}%"
    pts = lambda a, b: f"{(s[a]['mean'] - s[b]['mean']) * 100:+.1f} points"
    out = []
    sparc = s.get("sparc")
    if not sparc:
        return out
    newest = [m for m in ("sparc-3", "sparc-3-long") if m in s]
    if newest:
        best3 = max(newest, key=lambda m: s[m]["mean"])
        vs = [f"{name(m, label)} {pct(s[m]['mean'])} ({pts(best3, m)})" for m in ("snn-standard", "mlp-layout") if m in s]
        out.append(f"<b>{name(best3, label)} reaches {pct(s[best3]['mean'])}</b> (± {s[best3]['sd'] * 100:.1f}), against "
                   + "; ".join(vs) + (f"; {label} {pct(sparc['mean'])} and SPARC-dev-2 {pct(s['sparc-2']['mean'])}" if "sparc-2" in s else "")
                   + ".")
    peers = [m for m in ("mlp-layout", "snn-standard") if m in s]
    if peers:
        out.append(f"<b>Against its peers</b> (same size, same data): {label} reaches {pct(sparc['mean'])}; "
                   + ", ".join(f"{name(m, label)} {pct(s[m]['mean'])}" for m in peers) + ".")
    if "snn-standard" in s:
        out.append(f"<b>Against the standard spiking network</b> (the closest kind of model, minus space and physics): "
                   f"{pts('sparc', 'snn-standard')}.")
    abl = [(m, w) for m, w in (("sparc-no-move", "movement"), ("sparc-no-rewire", "rewiring"),
                                ("sparc-static", "movement and rewiring together")) if m in s]
    if abl:
        out.append("<b>What each part costs</b> (full model minus the version without it): "
                   + "; ".join(f"{w} {pts('sparc', m)}" for m, w in abl) + ".")
    exps = [m for m in ("sparc-guided", "sparc-learned", "sparc-settle", "sparc-2") if m in s]
    if exps:
        best = max(exps, key=lambda m: s[m]["mean"])
        out.append("<b>Physics that follows the learning signal</b> (change against " + label + "): "
                   + "; ".join(f"{name(m, label)} {pts(m, 'sparc')} ({pct(s[m]['mean'])})" for m in exps)
                   + f". Best: {name(best, label)}"
                   + (f", {pts(best, 'snn-standard')} against the standard spiking net" if "snn-standard" in s else "") + ".")
    sweep = [m for m in ("s2-gain", "s2-voltage", "s2-fast", "s2-window", "s2-nodale", "s2-dense", "s2-reach") if m in s]
    if sweep and "sparc-2" in s:
        ranked = sorted(sweep, key=lambda m: -s[m]["mean"])
        out.append("<b>Each change on top of SPARC-dev-2</b> (" + pct(s["sparc-2"]["mean"]) + "): "
                   + "; ".join(f"{name(m, label)[2:]} {pts(m, 'sparc-2')} ({pct(s[m]['mean'])})" for m in ranked) + ".")
        helps = [m for m in ranked if s[m]["mean"] > s["sparc-2"]["mean"]]
        peers = {m: s[m]["mean"] for m in ("snn-standard", "mlp-layout") if m in s}
        if helps and peers:
            best = helps[0]
            beat = [name(m, label) for m, v in peers.items() if s[best]["mean"] > v]
            out.append(f"<b>Best change: {name(best, label)[2:]}</b> at {pct(s[best]['mean'])}"
                       + (f", ahead of {', '.join(beat)}" if beat else ", still behind the peers") + ".")
    if "cnn" in s:
        out.append(f"<b>References are not competitors.</b> The small CNN ({pct(s['cnn']['mean'])}) has knowledge about "
                   f"images built into its shape (nearby pixels belong together, a stroke means the same anywhere), so it "
                   f"shows the ceiling on this data, as logistic regression shows the floor.")
    if "ms_per_image" in sparc and "mlp-layout" in s and data.get("timing") == "each model alone":
        out.append(f"<b>Speed doesn't change the scores:</b> every model saw the same images. {label} takes "
                   f"{sparc['ms_per_image']:.2f} ms per training image against {s['mlp-layout']['ms_per_image']:.3f} ms, because "
                   f"it simulates {data.get('ticks', 60)} ms of spiking per image on an ordinary CPU.")
    return out


def build_html(data):
    label, summary, epochs = data["label"], data["summary"], data["epochs"]
    groups = tiers_of(data)
    models = [m for _, ms in groups for m in ms]
    pct = lambda v: f"{v * 100:.1f}%"
    timed = "ms_per_image" in summary[models[0]]
    result_rows = grouped_rows(groups, lambda m: (
        f"<td class='model'>{html.escape(name(m, label))}</td><td class='what'>{html.escape(DESCRIPTIONS.get(m, ''))}</td>"
        f"<td class='num'><b>{pct(summary[m]['mean'])}</b> ± {summary[m]['sd'] * 100:.1f}</td>"
        f"<td class='num'>{summary[m]['params']:,}</td><td class='num'>{time_cell(summary[m])}</td>"), 5)
    epoch_rows = grouped_rows(groups, lambda m: f"<td>{html.escape(name(m, label))}</td>" + "".join(
        f"<td class='num'>{pct(v)}</td>" for v in summary[m]["per_epoch"]), epochs + 1)
    eff = ""
    if all("ops" in summary[m] for m in models):
        eff_rows = grouped_rows(groups, lambda m: (
            f"<td class='model'>{html.escape(name(m, label))}</td><td class='num'>{pct(summary[m]['mean'])}</td>"
            f"<td class='num'>{summary[m]['params']:,}</td><td class='num'>{summary[m]['ops']:,}</td>"
            f"<td class='num'>{summary[m]['ms_per_image']:.3f}</td>"
            f"<td class='num'><b>{summary[m]['acc_per_k_params']:.2f}</b></td>"
            f"<td class='num'><b>{summary[m]['acc_per_m_ops']:,.0f}</b></td>"), 7)
        eff = f"""
<h2 style="break-before: page">Efficiency</h2>
<p class="caption">Up and to the left = more accuracy for less. Horizontal scales are logarithmic (each line is 10x).</p>
{scatter(models, summary, label, "params", "Learned numbers (size of the model)")}
{scatter(models, summary, label, "ops", "Operations per image (work to read one digit)")}
<table><tr><th>Model</th><th class="num">Held-out acc.</th><th class="num">Learned numbers</th><th class="num">Operations / image</th>
<th class="num">ms / training image</th><th class="num">Acc. per 1k learned</th><th class="num">Acc. per 1M ops</th></tr>{eff_rows}</table>
<div class="caption">Acc. per 1k learned = accuracy points per 1,000 learned numbers; acc. per 1M ops = accuracy points per
million operations per image (higher = more efficient). These ratios favour small models, since accuracy doesn't grow in a
straight line with size, so read them with the charts. Operations: multiply-adds for ordinary networks; for spiking ones,
synaptic operations (each spike times the connections it travels down) plus the image's input weights.</div>"""
    legend = "".join(f'<span><i style="background:{COLORS.get(m, "#9aa3b2")}"></i>{html.escape(name(m, label))}</span>' for m in models)
    date = data["date"].replace("T", " ")
    curve_models = [m for t, ms in groups if t != "References" for m in ms]
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{label} benchmark</title><style>
@page {{ size: A4; margin: 14mm 15mm; }}
h2, table, svg {{ break-inside: avoid; }}
body {{ font-family: Helvetica, Arial, sans-serif; color: #111827; font-size: 10.5pt; line-height: 1.45; margin: 0; }}
h1 {{ font-size: 20pt; margin: 0 0 2px; letter-spacing: -0.01em; }}
.sub {{ color: #6b7280; margin-bottom: 12px; }}
h2 {{ font-size: 13pt; margin: 18px 0 6px; border-bottom: 2px solid #111827; padding-bottom: 3px; }}
.box {{ background: #f4f6f9; border-left: 4px solid {SPARC_COLOR}; padding: 8px 14px; border-radius: 4px; }}
.box ul {{ margin: 0; padding-left: 18px; }} .box li {{ margin: 4px 0; }}
table {{ width: 100%; border-collapse: collapse; font-size: 9pt; margin-top: 6px; }}
th {{ text-align: left; color: #6b7280; font-weight: 600; border-bottom: 1px solid #d1d5db; padding: 5px 6px; }}
td {{ border-bottom: 1px solid #eceef2; padding: 4px 6px; vertical-align: top; }}
tr.tier td {{ background: #f4f6f9; font-weight: 700; font-size: 8.5pt; letter-spacing: 0.04em; text-transform: uppercase; color: #374151; padding-top: 6px; }}
tr.tier td span {{ text-transform: none; letter-spacing: 0; font-weight: 400; color: #6b7280; }}
.model {{ white-space: nowrap; }}
.what {{ color: #4b5563; }}
.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
tr.sparc td {{ background: #fff1f1; }}
.caption {{ color: #6b7280; font-size: 8.5pt; margin-top: 2px; }}
.legend span {{ display: inline-block; margin-right: 12px; }}
.legend i {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }}
</style></head><body>
<h1>{label} benchmark: peers, ablations and references</h1>
<div class="sub">{label}: Spatial Physics-driven Adaptive-spiking Rewiring Circuit · MNIST digits · {date}</div>

<div class="box"><ul>{''.join(f'<li>{f}</li>' for f in findings(data, label))}</ul></div>

<h2>Held-out accuracy</h2>
<div class="caption">Bar = mean over seeds · line = ± 1 sd · dots = each seed. Accuracy on {data['holdout']:,} images no model
ever trains on, after {epochs} epochs.</div>
{bar_chart(groups, summary, label)}

<h2 style="break-before: page">Results</h2>
<table><tr><th>Model</th><th>What it is</th><th class="num">Held-out acc.</th><th class="num">Learned numbers</th>
<th class="num">{"ms / training image" if timed else "Time / run"}</th></tr>{result_rows}</table>
<div class="caption">Learned numbers = trainable values (for spiking models: connection weights at the end of training,
biases, thresholds and the image's input weights).</div>

<h2>Learning over time</h2>
{epoch_chart(curve_models, summary, label, epochs)}
<table><tr><th>Model</th>{''.join(f'<th class="num">Epoch {e + 1}</th>' for e in range(epochs))}</tr>{epoch_rows}</table>
<div class="caption">Held-out accuracy after each epoch, mean over seeds (references left out of the chart).</div>
{eff}

<h2 style="break-before: page">Is this fair?</h2>
<ul>
<li><b>Same data for every model:</b> the first 40,000 images of Kaggle MNIST train.csv, the same shuffled order, batches
of {data['batch']}, {epochs} epochs, seeds {', '.join(map(str, data['seeds']))}; all tested on the last {data['holdout']:,}.
Every model sees exactly the same images, so a slower model is never cut short: speed changes the time column, not the
scores.</li>
<li><b>Peers are the comparison that counts.</b> <i>Dense, SPARC layout</i> has exactly {label}'s neurons (25, 36, 36,
36, 25, then 10 answers) as an ordinary fully connected network. The <i>standard spiking net</i> is the textbook kind of
spiking network: simple threshold neurons, the same layout, every connection, no space, distance or physics. It's the
closest relative {label} has.</li>
<li><b>Ablations</b> keep {label}'s lifelike neurons and switch parts off: <i>no movement</i> (nodes stay where they start,
rewiring stays on), <i>no rewiring</i> (nodes move, no growing or pruning), <i>frozen</i> (neither).</li>
<li><b>References</b> are context, not competition: logistic regression is the floor; the 784-128-10 net shows what four
times the size buys; the CNN has image knowledge built into its structure, which no learning rule earns, so it marks the
ceiling.</li>
<li><b>Settings:</b> ordinary networks use Adam at {data['baseline_lr']} (PyTorch's usual); spiking ones Adam 0.003,
cross-entropy on the answer neurons' spike counts and a keep-alive rule (every neuron fires at least 5 Hz).
<b>Timing:</b> {html.escape(data.get('timing', 'each model alone'))}, {data.get('threads', '?')} CPU threads, training only.</li>
</ul>
<p class="caption">Every benchmark is appended to results/benchmarks/history.csv, so SPARC-dev-2 and later versions are compared on these
same terms.</p>
</body></html>"""


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else max(OUT.glob("*_benchmark_*.json"), key=lambda p: p.stat().st_mtime)
    data = json.loads(path.read_text())
    pdf = path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(build_html(data))
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    main()
