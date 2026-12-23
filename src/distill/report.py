"""Offline study report. Takes only summary statistics and public run metadata."""

import math
from html import escape

from .metrics import SYSTEMS


NAMES = dict(teacher="Teacher", original="Original", pure="Pure", hybrid="Hybrid")
METHODS = dict(bs="Black–Scholes", crr="CRR tree", mc="Monte Carlo sample")
ARMS = ("pure", "hybrid")
COHORTS = dict(moneyness="Moneyness", maturity="Maturity", style="CRR exercise", range="Range")
COLORS = dict(teacher="#c4c8da", original="#92b4eb", pure="#ebbc75", hybrid="#56dbc6")
PROFILES = dict(smoke="Offline fixture", pilot="Technical pilot", full="Held-out results")


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _num(value):
    if value is None:
        return "—"
    if 0 < abs(value) < 0.001 or abs(value) >= 100000:
        return f"{value:.3g}"
    return f"{value:,.3f}"


def _gap(value):
    return f"{value * 100:+.2f}" if value else "0.00"


def _ci(pair):
    if pair["lower"] is None:
        return "unavailable"
    return f'{_gap(pair["lower"])} to {_gap(pair["upper"])}'


def _pair(group, left, right):
    return next(p for p in group["pairs"] if p["left"] == left and p["right"] == right)


def _lead(group, profile):
    if profile == "smoke":
        return "Fixture data only. These numbers test the reporting pipeline and describe no real model."
    text = []
    for who, left, right in [
        ("Pure distillation", "pure", "original"),
        ("Hybrid training", "hybrid", "pure"),
    ]:
        p = _pair(group, left, right)
        gap = p["difference"]
        subject = "the original student" if right == "original" else "pure distillation"
        if gap:
            direction = "higher" if gap > 0 else "lower"
            text.append(f"{who} scored {abs(gap) * 100:.2f} percentage points {direction} than {subject}.")
        else:
            text.append(f"{who} matched {subject} on hit rate.")
    uncertain = [p for p in [_pair(group, "pure", "original"), _pair(group, "hybrid", "pure")]
                 if p["lower"] is None or p["lower"] <= 0 <= p["upper"]]
    if len(uncertain) == 2:
        text.append("Neither comparison establishes a clear advantage.")
    elif uncertain:
        text.append(f'The {NAMES[uncertain[0]["left"]].lower()} comparison remains uncertain.')
    if profile == "pilot":
        text.append("This pilot checks the pipeline. Full-run findings are pending.")
    return " ".join(text)


def _breakeven(context, arm):
    if context["profile"] == "smoke":
        return "—"
    info = context["inference"]
    gain_ms = info["teacher"]["latency_ms"] - info[arm]["latency_ms"]
    if gain_ms <= 0:
        return "No speedup"
    cost_seconds = context["label_seconds"] + context["training"][arm]["seconds"]
    return f"{math.ceil(1000 * cost_seconds / gain_ms):,}"


def summary(metrics, context):
    """Return a README section, without modifying files or re-running inference."""
    _check(metrics, context)
    profile = context["profile"]
    group = metrics["overall"]
    lines = [
        f'## {PROFILES[profile]}',
        "",
        _lead(group, profile),
        "",
        f'{group["count"]:,} questions in {group["families"]:,} scenario families. '
        "A hit falls within the larger of $0.05 per share and 1% of the reference price. "
        "Missing and invalid responses count as misses. MAE uses valid outputs.",
        "",
        "| System | Hits | Hit rate | Valid | MAE (USD/share) | Mean ms/question |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        s = group["systems"][system]
        timing = context["inference"][system]
        lines.append(f'| {NAMES[system]} | {s["hits"]} | {_pct(s["hit_rate"])} | {s["valid"]} | '
                     f'{_num(s["mae"])} | {_num(timing["latency_ms"])} |')
    if profile != "smoke":
        lines += ["", "Paired hit-rate differences in percentage points with 95% family bootstrap intervals", ""]
        for left, right in [("pure", "original"), ("hybrid", "original"), ("hybrid", "pure"),
                            ("pure", "teacher"), ("hybrid", "teacher")]:
            pair = _pair(group, left, right)
            lines.append(f'- {NAMES[left]} minus {NAMES[right]} {_gap(pair["difference"])} ({_ci(pair)})')
        lines += ["", "These synthetic tasks measure numerical accuracy on fixed inputs. "
                  "They cannot establish market prices or general financial reasoning."]
    if profile == "full":
        lines += ["", "See the [offline report](reports/index.html) for methods, failure counts, "
                  "uncertainty and estimates of the time needed to recover training costs."]
    return "\n".join(lines) + "\n"


def _table(headers, rows, label):
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    body = "".join(
        f'<tr><th scope="row">{r[0]}</th>' + "".join(f"<td>{v}</td>" for v in r[1:]) + "</tr>"
        for r in rows
    )
    return (f'<div class="scroll"><table aria-label="{escape(label)}">'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def _name(system):
    return f'<span class="name" style="--ink:{COLORS[system]}">{NAMES[system]}</span>'


def _scores(scores, label):
    rows = []
    for system in SYSTEMS:
        s = scores[system]
        n = s["assigned"]
        rows.append([_name(system), f'{s["hits"]}/{n}', _pct(s["hit_rate"]),
                     f'{s["valid"]}/{n}', _pct(s["coverage"]),
                     *[_num(s[k]) for k in ("mae", "rmse", "median", "p95")]])
    return _table(["System", "Hits", "Hit rate", "Valid", "Coverage", "MAE", "RMSE", "Median", "P95"],
                  rows, label)


def _bars(scores):
    bars = []
    for s in SYSTEMS:
        rate = scores[s]["hit_rate"]
        bars.append(f'<div class="bar">{_name(s)}<span class="track">'
                    f'<i style="background:{COLORS[s]};width:{rate * 100:.4f}%"></i></span>'
                    f'<strong>{_pct(rate)}</strong></div>')
    return '<div aria-hidden="true" class="bars">' + "".join(bars) + "</div>"


def _pair_table(group, label):
    pairs = group["pairs"]
    extent = max(abs(p[k] or 0) for p in pairs for k in ("lower", "upper", "difference"))
    extent = max(0.01, math.ceil(extent * 100) / 100)
    scale = 50 / extent
    rows = []
    for p in pairs:
        gap = p["difference"]
        band = ""
        if p["lower"] is not None:
            x = 50 + scale * p["lower"]
            w = scale * (p["upper"] - p["lower"])
            band = f'<i style="left:{x:.3f}%;width:{w:.3f}%"></i>'
        position = 50 + scale * gap
        marker = (f'<span class="interval" aria-hidden="true">{band}'
                  f'<b style="left:{position:.3f}%"></b></span>')
        rows.append([f'{NAMES[p["left"]]} − {NAMES[p["right"]]}', p["left_only"], p["right_only"],
                     _gap(gap), marker, _ci(p)])
    return _table(["Pair", "First only", "Second only", "Gap (pp)",
                   f'<div class="axis"><span>−{extent * 100:.0f}</span>0<span>+{extent * 100:.0f}</span></div>',
                   "95% interval (pp)"], rows, label)


def _cohorts(metrics):
    rows = []
    for key, name in COHORTS.items():
        for category, group in metrics["by_" + key].items():
            s = group["systems"]
            rows.append([f"{name} · {escape(category)}", group["count"], group["families"],
                         *[_pct(s[k]["hit_rate"]) for k in SYSTEMS]])
    return _table(["Slice", "Questions", "Families", *NAMES.values()], rows, "Hit rates by contract slice")


def _failures(metrics):
    overall = metrics["overall"]
    sentences = []
    for arm in ARMS:
        p = _pair(overall, arm, "teacher")
        s = overall["systems"][arm]
        misses = s["assigned"] - s["hits"]
        invalid = s["assigned"] - s["valid"]
        detail = f'{invalid} invalid or missing and {misses - invalid} outside tolerance'
        sentences.append(f'<p><strong>{NAMES[arm]}</strong> hit {p["left_only"]} questions the teacher missed. '
                         f'The teacher alone hit {p["right_only"]} in this pairing. '
                         f'The adapter missed {misses} in total ({detail}).</p>')
    for key, group in metrics["by_method"].items():
        pairs = [_pair(group, arm, "teacher") for arm in ARMS]
        counts = [f'{NAMES[arm]} {p["left_only"]}/{p["right_only"]}' for arm, p in zip(ARMS, pairs)]
        sentences.append(f'<p><strong>{METHODS[key]}</strong> · {" · ".join(counts)}</p>')
    return ("".join(sentences[:2]) + "<p>By method, each pair gives student-only hits / teacher-only hits.</p>"
            + "".join(sentences[2:]))


def _plot(series, xmax, xlabel, xticks):
    # SVG annotations are duplicated in the table directly below each plot.
    chart = ['<svg class="plot" viewBox="0 0 500 244" aria-hidden="true">']
    for y in range(0, 101, 25):
        v = 194 - 1.7 * y
        chart.append(f'<path d="M58 {v} H468" stroke="#344356"/>'
                     f'<text x="48" y="{v+4}" text-anchor="end">{y}%</text>')
    for val, label in xticks:
        x = 58 + 410 * val / xmax
        chart.append(f'<text x="{x}" y="215" text-anchor="middle">{label}</text>')
    for i, (system, pairs) in enumerate(series.items()):
        points = [(58 + 410 * x / xmax, 194 - 170 * y) for x, y in pairs]
        color = COLORS[system]
        if len(points) > 1:
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            chart.append(f'<polyline fill="none" points="{coords}" stroke="{color}" stroke-width="2.5"/>')
        for x, y in points:
            # Concentric outlines remain distinct for exact ties.
            radius = 3 + 2.6 * (len(series) - i - 1)
            chart.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.1f}" fill="none" '
                         f'stroke="{color}" stroke-width="2.2"/>')
    chart.append(f'<text x="263" y="239" text-anchor="middle">{xlabel}</text></svg>')
    return "".join(chart)


def _validation(context):
    curves = {a: list(enumerate(context["training"][a]["validation"], 1)) for a in ARMS}
    n = context["epochs"]
    if any(len(v) != n for v in curves.values()):
        raise ValueError("Expected one validation result per scheduled epoch")
    plot = _plot(curves, n + 0.5, "Training epoch", [(i, str(i)) for i in range(1, n + 1)])
    rows = [[_name(a), *[_pct(v) for _, v in curves[a]]] for a in ARMS]
    return plot + _table(["Validation hit rate", *[f"Epoch {i}" for i in range(1, n + 1)]], rows, "Validation")


def _latency(context, overall):
    inference = context["inference"]
    values = {s: [(inference[s]["latency_ms"], overall["systems"][s]["hit_rate"])] for s in SYSTEMS}
    high = max(max(v[0][0] for v in values.values()) * 1.05, 0.001)
    xticks = [(x, f"{x:.3g}") for x in [0, high / 4, high / 2, high * 3 / 4, high]]
    rows = []
    for s in SYSTEMS:
        t = inference[s]
        rows.append([_name(s), _pct(values[s][0][1]), _num(t["latency_ms"]),
                     _num(t["throughput"]), _num(t["peak_mb"])])
    return _plot(values, high, "Mean ms per question", xticks) + _table(
        ["System", "Hit rate", "ms", "Q/s", "Peak MiB"], rows, "Inference efficiency")


def _cost(context):
    runs = context["training"]
    costs = []
    for arm in ARMS:
        t = runs[arm]
        costs.append([_name(arm), t["steps"], t.get("passes", "—"), t.get("supervised_tokens", "—"),
                      _num(t["seconds"]), _num(t["peak_mb"]), _breakeven(context, arm)])
    table = _table(["Adapter", "Steps", "Passes", "Target tokens", "Seconds", "Peak MiB",
                    "Break-even uses"], costs, "Training cost per independent recipe")
    return (table + f'<p>Generating training labels took {_num(context["label_seconds"])} s. '
            "For each recipe, add that time once to training time including validation. Divide by the "
            "teacher’s mean time per question minus the trained student’s mean time, in seconds. Round up. "
            "This estimate assumes the same hardware, task mix and batch size. It excludes final evaluation, "
            "setup and model loading outside those stages. A faster answer can still be less accurate.</p>")


def _details(metrics):
    parts = []
    for key, group in metrics["by_method"].items():
        name = METHODS[key]
        parts += [f'<h3>{name} · {group["count"]:,} questions</h3>', _scores(group["systems"], name),
                  "<details><summary>Common valid subset and paired differences</summary>",
                  _scores(group["common_valid"], name + " common valid"),
                  _pair_table(group, name + " paired differences"), "</details>"]
    return "".join(parts)


def _identity(context):
    if context["profile"] == "smoke":
        return "<p>Offline fixture with a fake teacher and a tiny local model.</p>"
    rows = [[role.title(), escape(context[role]), f'<code>{escape(context[role + "_revision"])}</code>']
            for role in ("teacher", "student")]
    precision = "4-bit NF4" if context["nf4"] else escape(context["dtype"])
    return (_table(["Role", "Upstream checkpoint", "Revision"], rows, "Model provenance")
            + f'<p>{escape(context["gpu"])} · Teacher {precision} · Student {escape(context["dtype"])} · '
            f'Seed {context["seed"]} · Greedy decoding · Up to {context["max_new_tokens"]} new tokens · '
            f'Pilot protocol version {context.get("repair", 0)} · One attempt per test question.</p>')


def _stages(context):
    rows = [[escape(k.replace("_", " ")), _num(v)] for k, v in sorted(context["stages"].items())]
    rows.append(["Profile stages through scoring", _num(context["total_seconds"])])
    if "wall_seconds" in context:
        rows.append(["Elapsed since pilot start", _num(context["wall_seconds"])])
    return (_table(["Stage", "Wall time (s)"], rows, "Stage durations") +
            "<p>Stage times include model loading. Elapsed time includes pauses, any pilot format "
            "revisions and interim publication. Both measures exclude installation, model downloads "
            "and delivery after scoring. Peak memory measures allocated CUDA tensors.</p>")


STYLE = """
:root{color-scheme:dark;--bg:#0b121c;--text:#f0f4fa;--muted:#b1bfd1;--line:#2b3949;
--panel:#101c2b;--accent:#56dbc6}
*{box-sizing:border-box}
body{margin:0 auto;padding:0 5%;max-width:1250px;background:var(--bg);color:var(--text);
font:16px/1.55 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
header{padding:52px 0 24px}
h1,h2,h3{letter-spacing:-.028em;font-weight:600;line-height:1.12;margin:0 0 16px}
h1{font-size:clamp(34px,5.2vw,64px);margin-top:14px}
h2{font-size:clamp(26px,3.7vw,36px)}
h3{font-size:21px;margin-top:32px}
p{color:var(--muted);max-width:90ch;margin:14px 0}
strong{color:var(--text);font-weight:600}
.tag{color:var(--accent);font-size:13px;font-weight:600;letter-spacing:.115em;text-transform:uppercase}
.lead{font-size:clamp(18px,2.15vw,23px);max-width:73ch;color:var(--text);line-height:1.48}
section,footer{padding:36px 0;border-top:1px solid var(--line)}
.bars{margin:24px 0 6px;max-width:930px;padding:5px 0}
.bar{display:grid;grid-template-columns:92px 1fr 72px;gap:10px;align-items:center;margin:10px 0}
.bar strong{text-align:right}
.track{display:block;background:var(--line);height:10px}
.track i{display:block;height:100%}
.name{color:var(--ink);font-weight:600}
.scroll{overflow-x:auto;margin:18px 0 12px}
table{border-collapse:collapse;width:100%;white-space:nowrap;line-height:1.35}
td,th{border-bottom:1px solid var(--line);padding:12px 10px;text-align:right;font-size:15px}
th:first-child{padding-left:0;text-align:left}
td:last-child,th:last-child{padding-right:0}
th{font-weight:500}
thead th{color:var(--muted);font-size:13px;font-weight:600;border-color:#536178}
tbody tr:hover{background:var(--panel)}
.axis,.interval{display:flex;position:relative;min-width:116px;width:100%;justify-content:space-between}
.interval{height:20px;align-items:center;background:linear-gradient(90deg,transparent calc(50% - 1px),
#8090a5 50%,transparent calc(50% + 1px))}
.interval i,.interval b{display:block;position:absolute;background:var(--accent)}
.interval i{height:3px}
.interval b{width:9px;height:9px;border-radius:50%;transform:translateX(-50%)}
details{margin:12px 0 20px}
summary{cursor:pointer;color:var(--accent);font-size:15px}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:32px}
.columns>div{min-width:0}
.plot{display:block;width:100%;background:var(--panel);margin-top:20px;padding:10px}
.plot text{font-size:13px;fill:var(--muted)}
.flow{list-style:none;display:grid;grid-template-columns:1fr 20px 1fr 20px 1fr;align-items:center;
gap:12px;background:var(--panel);padding:22px 24px;color:var(--muted)}
.flow li strong{display:block;font-size:17px;margin-bottom:5px}
.arrow{color:var(--accent);font-size:21px;text-align:center}
footer{color:var(--muted);font-size:14px;margin-bottom:28px}
@media(max-width:920px){.columns{grid-template-columns:1fr;gap:0}.flow{grid-template-columns:1fr;gap:4px}
.arrow{transform:rotate(90deg)}.plot{max-width:620px}header{padding-top:34px}}
@media(max-width:550px){.bar{grid-template-columns:66px 1fr 58px;font-size:14px}
section{padding:26px 0}td,th{font-size:14px}.tag{font-size:11px}.flow{padding:16px}}
"""


def _check(metrics, context):
    """Fail closed on incompatible or partial summaries."""
    if context["seed"] != metrics["protocol"]["seed"]:
        raise ValueError("Evaluation seed changed")
    overall = metrics["overall"]
    for field in ("method", *COHORTS):
        groups = metrics["by_" + field].values()
        expected = metrics["by_method"].get("crr") if field == "style" else overall
        if not expected and not groups:
            continue
        if sum(g["count"] for g in groups) != expected["count"]:
            raise ValueError("Unreconciled cohort counts")
        for system in SYSTEMS:
            for key in ("assigned", "hits", "valid"):
                if sum(g["systems"][system][key] for g in groups) != expected["systems"][system][key]:
                    raise ValueError("Unreconciled cohort totals")
    for s in SYSTEMS:
        result = overall["systems"][s]
        if not (0 <= result["hits"] <= result["valid"] <= result["assigned"] == overall["count"]):
            raise ValueError("Inconsistent test denominators")
        if result["hit_rate"] != result["hits"] / result["assigned"]:
            raise ValueError("Inconsistent hit rate")
        if result["coverage"] != result["valid"] / result["assigned"]:
            raise ValueError("Inconsistent coverage")
        values = context["inference"][s]
        if any(not (0 <= values[k] < math.inf) for k in ("latency_ms", "peak_mb", "throughput")):
            raise ValueError("Invalid inference timings")


def render(metrics, context):
    """Return a self-contained UTF-8 HTML document with table equivalents for charts."""
    _check(metrics, context)
    profile = context["profile"]
    title = PROFILES[profile]
    group = metrics["overall"]
    resamples = metrics["protocol"]["resamples"]
    methods = _details(metrics)
    common = group["common_valid"]["teacher"]["assigned"]
    intro = ("Fixture timings do not measure production model performance." if profile == "smoke" else
             "Batch size one after warm-up, with GPU synchronization. Throughput is in questions per second. "
             "Peak GPU memory is in MiB.")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} | Distillation for option pricing</title>
<style>{STYLE}</style>
</head>
<body>
<header>
<div class="tag">Local model study &nbsp; / &nbsp; {title}</div>
<h1>Distillation for option pricing</h1>
<p class="lead">{_lead(group, profile)}</p>
<p>{group["count"]:,} synthetic questions &nbsp; · &nbsp; {group["families"]:,} scenario families
&nbsp; · &nbsp; Four systems</p>
{_bars(group["systems"])}
</header>
<main>
<section>
<h2>Accuracy on the same questions</h2>
<p>A hit is a finite price within the larger of <strong>$0.05 per share</strong> and
<strong>1% of the reference</strong>. Every assigned question counts. Missing, invalid and
nonfinite outputs are misses.</p>
{_scores(group["systems"], "All assigned questions")}
<p>Errors use each system’s valid answers, in USD per share. MAE is mean absolute error.
RMSE is root mean squared error. Median and P95 are the 50th and 95th percentiles of
absolute error. A dash marks an unavailable measurement.</p>
<details><summary>Compare errors on the {common:,} questions all four systems answered validly</summary>
{_scores(group["common_valid"], "Common valid answers")}</details>
</section>
<section>
<h2>How much did hit rates change?</h2>
<p>Each gap subtracts the second system’s hit rate from the first in percentage points (pp).
The two count columns show questions only one of the pair got right.</p>
{_pair_table(group, "Paired hit-rate gaps")}
<p>The vertical line marks zero. A 95% interval crossing or touching zero leaves the direction uncertain.
For each of {resamples:,} bootstrap samples, whole scenario families were drawn with replacement,
keeping every system’s answer together. This measures sampling uncertainty across contracts.
It does not simulate the teacher or quantify training-seed variation. Intervals are descriptive
and unadjusted for multiple comparisons. A single family cannot support an interval.</p>
<h3>Where did the students miss?</h3>
{_failures(metrics)}
</section>
<section>
<h2>Accuracy by pricing method</h2>
<p>Each reference uses the exact inputs shown to the models. CRR uses the stated tree depth and
exercise rule. The sample task discounts payoffs from the listed terminal prices, so its target
can differ from the theoretical option value.</p>
{methods}
<h3>Hit rates by contract slice</h3>
{_cohorts(metrics)}
<p>ATM means spot is within 5% of strike. ITM and OTM mean in and out of the money
outside that band. Short maturities are under three months and long maturities exceed one year.
The exercise comparison uses tree questions only. Held-out questions use volatility outside the
training range. Small slices can have large sampling errors.</p>
</section>
<section>
<h2>Learning and inference</h2>
<ol class="flow">
<li><strong>Shared training prompts</strong>Frozen teacher answers and independent numerical references.</li>
<li class="arrow" aria-hidden="true">→</li>
<li><strong>Two fresh adapters</strong>Pure learns teacher answers. Hybrid weights teacher and
reference losses equally.</li>
<li class="arrow" aria-hidden="true">→</li>
<li><strong>Frozen comparison</strong>Teacher, original student and both final adapters face one test set.</li>
</ol>
<p>Each answer’s loss averages its supervised tokens. Both adapters follow the same schedule
of {context["epochs"]} {"epoch" if context["epochs"] == 1 else "epochs"}. Validation tracks learning.
The final scheduled checkpoints determine test results.</p>
<div class="columns">
<div><h3>Validation hit rate</h3>{_validation(context)}</div>
<div><h3>Test hit rate vs. latency</h3>{_latency(context, group)}</div>
</div>
<p>{intro}</p>
<h3>Can faster inference recover training time?</h3>
{_cost(context)}
<p>Independent solver mean <strong>{_num(context["solver_ms"])} ms per question</strong>
across the same test mix. For specified contracts, use the numerical solver when accuracy,
reproducibility or a known exercise rule matters. It directly computes the target without training.</p>
</section>
<section>
<h2>Run record</h2>
{_identity(context)}
{_stages(context)}
</section>
</main>
<footer>This educational experiment uses synthetic contracts. Its results cannot establish tradable
market prices or general financial reasoning.</footer>
</body>
</html>
"""
