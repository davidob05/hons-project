import argparse
import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hons.scripts import plot_gating as pg

TEXT = '#191919'
MUTED = '#666666'
GRID = '#e6e6e6'
DOTS = '#a8a8a8'
PUBLISHED = '#4d4d4d'
BLUE = '#257de0'
ORANGE = '#f47230'
MEASURES = [('rr', "RR′", "recip_rank'"), ('ap', "AP′", "ap'"), ('ndcg', "NDCG′", "ndcg'"), ('rbp', "RBP′ (p = 0.8)", "rbp'(p=0.8)")]
RULE_BASE = 'bm25 gap:quantile:0.5'
LABELLED = {'dmnr-harr-t58z05-tr': ((4, 6), 'left'), 'ncsu-local': ((-6, -14), 'right'), 'Dave bm25 gemma3': ((-8, -16), 'right')}
LEVELS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def envelope(points: list[tuple[float, float]]):
    hull: list[tuple[float, float]] = []
    for p in sorted(set(points)):
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= 0:
            hull.pop()
        hull.append(p)
    peak = max(hull, key=lambda p: p[1])

    def value(a: float) -> float | None:
        if a > hull[-1][0] + 1e-12:
            return None
        if a <= peak[0]:
            return peak[1]
        for (a0, v0), (a1, v1) in zip(hull, hull[1:]):
            if a0 <= a <= a1:
                return v0 + (v1 - v0) * (a - a0) / (a1 - a0) if a1 > a0 else max(v0, v1)
        return None

    return value


def depth_of(path: Path) -> int | str:
    if 'docgate' in path.stem:
        return 'doc'
    return int(re.search(r'_d(\d+)', path.stem).group(1))


def depth_name(depth: int | str) -> str:
    return 'per-document gate, up to 5 documents' if depth == 'doc' else f'depth {depth}'


def file_tag(depth: int | str) -> str:
    return 'docgate' if depth == 'doc' else f'd{depth}'


def panels_for(best: dict) -> list[tuple[str, str, int | str]]:
    if 'doc' in best:
        return [('rr', "RR′", 'doc'), ('ap', "AP′", 'doc'), ('ndcg', "NDCG′", 'doc'), ('rbp', "RBP′ (p = 0.8)", 'doc')]
    return [('rr', "RR′ (depth 3)", 3), ('ap', "AP′ (depth 1)", 1), ('ndcg', "NDCG′ (depth 1)", 1), ('rbp', "RBP′ (p = 0.8, depth 1)", 1)]


def read_sweep(path: Path) -> list[dict]:
    return [r for r in csv.DictReader(open(path)) if r['stage'] == 'question' and r['signal'] == 'mix:lq' and r['rule'] == 'quantile']


def ratios(offsets: dict, depth: int | str) -> dict[str, list[float]]:
    ends = ('_d1', '_d3') if depth == 'doc' else (f'_d{depth}',)
    out = {}
    for key, _, name in MEASURES:
        out[key] = [v['all'][name] / v['six'][name] for run, v in offsets.items() if run.endswith(ends) and v['all']['abstention'] > 0.3 and v['six'][name] > 0]
    return out


def style(ax, title: str) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.set_title(title, color=TEXT, fontsize=11, loc='left')
    ax.set_xlim(0.45, 0.98)


def figure(published: list[dict], rule: list[dict], joint: list[dict], factors: dict, depth: int | str, out: Path, rule_base: str = RULE_BASE) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), dpi=180)
    fig.suptitle(f'Our history-only gates against the 35 published runs ({depth_name(depth)})', color=TEXT, fontsize=13, x=0.01, ha='left')
    grid = [0.45 + 0.0025 * i for i in range(int((0.975 - 0.45) / 0.0025) + 1)]
    for ax, (key, name, _) in zip([a for row in axes for a in row], MEASURES):
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        ax.plot([float(r['abstention']) for r in published], [float(r[key]) for r in published], linestyle='none', marker='o', markersize=4.5, color=DOTS, zorder=2)
        xs = [a for a in grid if pub(a) is not None]
        ax.plot(xs, [pub(a) for a in xs], color=PUBLISHED, linewidth=1.6, zorder=3)
        for r in published:
            if r['run'] in LABELLED:
                offset, align = LABELLED[r['run']]
                ax.annotate(r['run'], (float(r['abstention']), float(r[key])), textcoords='offset points', xytext=offset, ha=align, fontsize=7.4, color=TEXT)
        rule_f = envelope([(float(r['abstention']), float(r[key])) for r in rule])
        joint_f = envelope([(float(r['abstention']), float(r[key])) for r in joint])
        lo, mid, hi = min(factors[key]), statistics.median(factors[key]), max(factors[key])
        xs = [a for a in grid if rule_f(a) is not None and a >= min(float(r['abstention']) for r in rule) - 1e-9]
        ax.plot(xs, [rule_f(a) for a in xs], color=BLUE, linewidth=1.2, linestyle=(0, (1, 2)), zorder=4)
        ax.fill_between(xs, [rule_f(a) * lo for a in xs], [rule_f(a) * hi for a in xs], color=BLUE, alpha=0.16, linewidth=0, zorder=1)
        ax.plot(xs, [rule_f(a) * mid for a in xs], color=BLUE, linewidth=2.2, zorder=5)
        xs = [a for a in grid if joint_f(a) is not None]
        ax.plot(xs, [joint_f(a) * mid for a in xs], color=ORANGE, linewidth=1.8, linestyle=(0, (4, 2)), zorder=5)
        style(ax, name)
    for ax in axes[1]:
        ax.set_xlabel('Abstention', color=TEXT, fontsize=9.5)
    handles = [
        Line2D([], [], color=DOTS, linestyle='none', marker='o', markersize=4.5, label='Published run (31 topics, Table 1 of the overview)'),
        Line2D([], [], color=PUBLISHED, linewidth=1.6, label='Published frontier: best published run, or mix of two, at each abstention'),
        Line2D([], [], color=BLUE, linewidth=1.2, linestyle=(0, (1, 2)), label=f"Ours as scored: BM25 gap topic gate (quantile {rule_base.rsplit(':', 1)[1]}) + {'per-document ' if depth == 'doc' else ''}mix question quantile, 6 tuning topics only (easier than the 31)"),
        Line2D([], [], color=BLUE, linewidth=2.2, label='Ours, estimated on 31 topics: as scored × median 31-topic / 6-topic ratio of our earlier gated test runs'),
        Patch(facecolor=BLUE, alpha=0.16, label='Range of that estimate (lowest to highest ratio)'),
        Line2D([], [], color=ORANGE, linewidth=1.8, linestyle=(0, (4, 2)), label='Our joint frontier (best of 1,334 settings at each abstention, picked in hindsight), estimated on 31 topics'),
    ]
    measure = 'ap' if depth == 1 else 'rr'
    name = dict((k, n) for k, n, _ in MEASURES)[measure]
    header = ['What "best" means. Published frontier (dark grey): at each abstention, the best published run, or a mix of the two neighbouring runs on it. It runs through these runs (abstention):']
    lines = [f"{n.split(' ')[0]:<6} " + ' → '.join(f"{r['run']} ({float(r['abstention']):.2f})" for r in corners(published, k, 0.95)) for k, n, _ in MEASURES]
    tail = [f'Our joint frontier (orange, dashed): at each abstention, the best of all {len(joint):,} settings (topic gate × mix question quantile, open warm-up), picked in hindsight, × the median ratio;',
            f'between two settings it is a mix of the two. On {name} it uses (abstention as scored on the 6 topics; the other measures use nearly the same settings):']
    ours = [{**r, 'warmup': 'open'} for r in joint]
    key = [(header, lines), (tail, describe([r for r in corners(ours, measure, 0.95) if float(r['abstention']) >= 0.4]))]
    pg.finish(fig, handles, 'Official scorer and qrels, judged question-days only. Published runs abstaining under .45 are off the left edge. Ours: question BM25 + monoT5 + JEV order.', out, len(handles), key)


FULL_LABELLED = {'milgro-cd26-dense': ((24, -48), 'left'), 'dmnr-harr-t58z05-tr': ((-30, -34), 'right'), 'ncsu-local': ((-30, -34), 'right'), 'Dave bm25 gemma3': ((-40, -42), 'right')}


TOPIC_GATES = {'open': ('no topic gate', 'o'), 'mix:lq top3 pairs': ('mix top-3', 's'), 'bm25 gap': ('BM25 gap', '^'), 'jev:lq top3 pairs': ('JEV top-3', 'D'), 'bm25 best': ('BM25 best', 'v')}


def topic_gate(row: dict) -> tuple[str, str | None]:
    if row['base'] == 'open':
        return 'open', None
    signal, _, param = row['base'].split(':quantile:')[0], None, row['base'].split(':')[-1]
    return signal, param


def corners(rows: list[dict], key: str, until: float) -> list[dict]:
    hull: list[dict] = []
    for r in sorted(rows, key=lambda r: (float(r['abstention']), float(r[key]))):
        while len(hull) >= 2 and (float(hull[-1]['abstention']) - float(hull[-2]['abstention'])) * (float(r[key]) - float(hull[-2][key])) - (float(hull[-1][key]) - float(hull[-2][key])) * (float(r['abstention']) - float(hull[-2]['abstention'])) >= 0:
            hull.pop()
        hull.append(r)
    peak = max(range(len(hull)), key=lambda i: float(hull[i][key]))
    hull = hull[peak:]
    end = next((i for i, r in enumerate(hull) if float(r['abstention']) > until), len(hull) - 1)
    return hull[:end + 1]


def describe(rows: list[dict]) -> list[str]:
    groups: list[list[dict]] = []
    for r in rows:
        if groups and (topic_gate(groups[-1][-1])[0], groups[-1][-1]['warmup']) == (topic_gate(r)[0], r['warmup']):
            groups[-1].append(r)
        else:
            groups.append([r])

    def span(values: list[str], fmt) -> str:
        lo, hi = fmt(values[0]), fmt(values[-1])
        return lo if lo == hi else f'{lo} to {hi}'

    def q(v: str) -> str:
        return 'open' if v == 'open' else v

    lines = []
    for g in groups:
        signal, _ = topic_gate(g[0])
        name = TOPIC_GATES.get(signal, (signal, 'o'))[0]
        a = span([r['abstention'] for r in g], lambda v: f'{float(v):.2f}')
        gate = name if signal == 'open' else f"{name} topic gate at quantile {span(sorted({topic_gate(r)[1] for r in g}, key=float), str)}"
        qs = sorted({r['param'] for r in g}, key=lambda v: -1 if v == 'open' else float(v))
        question = 'question gate open' if qs == ['open'] else f"question gate q {span(qs, q)}"
        lines.append(f"abstention {a}:  {gate}, {question}, {g[0]['warmup']} warm-up")
    return lines


def full_range_figure(published: list[dict], best: dict[int, list[dict]], offsets: dict, out: Path) -> None:
    panels = panels_for(best)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.2), dpi=180)
    fig.suptitle('Our best frontier against the best published frontier, abstention 0 to .95', color=TEXT, fontsize=13, x=0.01, ha='left')
    grid = [0.0025 * i for i in range(int(0.95 / 0.0025) + 1)]
    for ax, (key, name, depth) in zip([a for row in axes for a in row], panels):
        factors = ratios(offsets, depth)[key]
        lo, mid, hi = min(factors), statistics.median(factors), max(factors)
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        ours = envelope([(float(r['abstention']), float(r[key])) for r in best[depth]])
        shown = [r for r in published if float(r['abstention']) <= 0.95 + 1e-9]
        ax.plot([float(r['abstention']) for r in shown], [float(r[key]) for r in shown], linestyle='none', marker='o', markersize=4.5, color=DOTS, zorder=2)
        xs = [a for a in grid if pub(a) is not None]
        ax.plot(xs, [pub(a) for a in xs], color=PUBLISHED, linewidth=1.8, zorder=3)
        xs = [a for a in grid if ours(a) is not None]
        ax.fill_between(xs, [ours(a) * lo for a in xs], [ours(a) * hi for a in xs], color=BLUE, alpha=0.16, linewidth=0, zorder=1)
        ax.plot(xs, [ours(a) * mid for a in xs], color=BLUE, linewidth=2.2, zorder=5)
        for r in corners(best[depth], key, 0.95):
            if float(r['abstention']) <= 0.95 + 1e-9:
                marker = TOPIC_GATES.get(topic_gate(r)[0], ('', 'o'))[1]
                ax.plot([float(r['abstention'])], [float(r[key]) * mid], linestyle='none', marker=marker, markersize=5.5, markeredgewidth=1.2, markeredgecolor=BLUE, markerfacecolor=BLUE if r['warmup'] == 'open' else 'white', zorder=7)
        for r in shown:
            if r['run'] in FULL_LABELLED:
                offset, align = FULL_LABELLED[r['run']]
                if float(r[key]) < 0.3 and r['run'] == 'milgro-cd26-dense':
                    offset = (offset[0], -offset[1])
                ax.annotate(r['run'], (float(r['abstention']), float(r[key])), textcoords='offset points', xytext=offset, ha=align, va='center', fontsize=7.4, color=TEXT, arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=0.7, shrinkA=2, shrinkB=3), zorder=6)
        style(ax, name)
        ax.set_xlim(0, 0.95)
        ax.set_ylim(0, None)
        ax.axvspan(0, 0.3, color='#f4f4f4', linewidth=0, zorder=0)
    for ax in axes[1]:
        ax.set_xlabel('Abstention', color=TEXT, fontsize=9.5)
    handles = [
        Line2D([], [], color=DOTS, linestyle='none', marker='o', markersize=4.5, label='Published run (31 topics, Table 1 of the overview)'),
        Line2D([], [], color=PUBLISHED, linewidth=1.8, label='Published frontier: best published run, or mix of two, at each abstention'),
        Line2D([], [], color=BLUE, linewidth=2.2, label='Our best frontier, estimated on 31 topics: best of every gate setting at each abstention (open and silent warm-up, picked in hindsight), × median 31/6 ratio'),
        Patch(facecolor=BLUE, alpha=0.16, label='Range of that estimate (lowest to highest 31/6 ratio of our earlier gated test runs)'),
        Patch(facecolor='#f4f4f4', label='Abstention under .3: the 31/6 ratio was measured on runs abstaining over .3, so the estimate here is an extrapolation'),
    ]
    blocks = [
        (['What "best" means. Published frontier (dark grey): at each abstention, the best published run, or a mix of the two neighbouring runs on it. It runs through these runs (abstention):'],
         [f"{n.split(' ')[0]:<6} " + ' → '.join(f"{r['run']} ({float(r['abstention']):.2f})" for r in corners(published, k, 0.95)) for k, n, _ in MEASURES]),
        (['Our best frontier (blue): at each abstention, the best of every setting below, picked in hindsight; between two markers it is a mix of the two. Every setting: topic BM25 shortlist of 5 → topic gate →',
          ('mix question gate: each shortlisted document whose mean JEV and monoT5 probability beats quantile q of the question\'s last 60 daily best scores is returned, up to 5, in question BM25 + monoT5 + JEV order.'
           if panels[0][2] == 'doc' else
           'mix question gate (mean JEV and monoT5 probability of the best shortlisted document beats quantile q of its own last 60 days) → top 3 in question BM25 + monoT5 + JEV order.'),
          'Which setting it uses where, on RR′ (abstention as scored on the 6 topics; the other three measures use nearly the same settings):'],
         describe(corners(best[panels[0][2]], 'rr', 0.95))),
    ]
    key_height = sum(0.19 * len(h) + 0.12 + 0.19 * len(l) + 0.14 for h, l in blocks)
    top_in, bottom_in = 2.55, 0.3 + 0.62 + key_height
    height = top_in + bottom_in + 7.0
    fig.set_size_inches(12, height)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 1 - 0.42 / height), ncol=1, frameon=False, fontsize=8.6, labelcolor=TEXT, handlelength=2.4)
    markers = [Line2D([], [], color=BLUE, linestyle='none', marker=m, markersize=5.5, markeredgewidth=1.2, markerfacecolor=BLUE, label=n) for s_, (n, m) in TOPIC_GATES.items() if any(topic_gate(r)[0] == s_ for d in best for r in corners(best[d], 'rr', 0.95))]
    markers += [Line2D([], [], color=MUTED, linestyle='none', marker='p', markersize=6, markeredgewidth=1.2, markerfacecolor=MUTED, label='filled: open warm-up'), Line2D([], [], color=MUTED, linestyle='none', marker='p', markersize=6, markeredgewidth=1.2, markerfacecolor='white', label='hollow: silent warm-up')]
    fig.legend(handles=markers, title='Each marker is one setting on our frontier, by its topic gate; between two markers the line is a mix of the two', title_fontsize=8.6, alignment='left', loc='upper left', bbox_to_anchor=(0.01, 1 - 1.72 / height), ncol=len(markers), frameon=False, fontsize=8.6, labelcolor=TEXT, handletextpad=0.3, columnspacing=1.4)
    y = bottom_in - 0.62
    for header, lines in blocks:
        for line in header:
            fig.text(0.01, y / height, line, fontsize=8.2, color=TEXT, va='top')
            y -= 0.19
        y -= 0.12
        for line in lines:
            fig.text(0.02, y / height, line, fontsize=8.0, color=TEXT, va='top', family='DejaVu Sans Mono')
            y -= 0.19
        y -= 0.14
    fig.text(0.01, 0.07 / height, 'Official scorer and qrels, judged question-days only. Ours: 6 test tuning topics scaled to 31. Warm-up: the first 30 days of a topic gate and 20 of a question gate, open (speaks) or silent.', fontsize=7.8, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.98, top=1 - top_in / height, bottom=bottom_in / height, hspace=0.26, wspace=0.16)
    fig.savefig(out, facecolor='white')
    plt.close(fig)


SYSTEMS = [('bm25 gap', 'BM25 gap', '#6a4ce2'), ('mix:lq top3 pairs', 'Mix top-3', '#ec4647'), ('jev:lq top3 pairs', 'JEV top-3', '#00b894')]


def system_rows(rows: list[dict], signal: str) -> list[dict]:
    return [r for r in rows if topic_gate(r)[0] in (signal, 'open')]


def systems_figure(published: list[dict], best: dict[int, list[dict]], offsets: dict, out: Path, noise: dict | None = None) -> None:
    panels = panels_for(best)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=180)
    fig.suptitle('Three systems, each at its best settings, against the best published frontier, abstention 0 to .95', color=TEXT, fontsize=13, x=0.01, ha='left')
    grid = [0.0025 * i for i in range(int(0.95 / 0.0025) + 1)]
    for ax, (key, name, depth) in zip([a for row in axes for a in row], panels):
        mid = statistics.median(ratios(offsets, depth)[key])
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        shown = [r for r in published if float(r['abstention']) <= 0.95 + 1e-9]
        ax.plot([float(r['abstention']) for r in shown], [float(r[key]) for r in shown], linestyle='none', marker='o', markersize=4.5, color=DOTS, zorder=2)
        xs = [a for a in grid if pub(a) is not None]
        ax.plot(xs, [pub(a) for a in xs], color=PUBLISHED, linewidth=1.8, zorder=3)
        for signal, _, colour in SYSTEMS:
            f = envelope([(float(r['abstention']), float(r[key])) for r in system_rows(best[depth], signal)])
            xs = [a for a in grid if f(a) is not None]
            ax.plot(xs, [f(a) * mid for a in xs], color=colour, linewidth=2.4 if signal == 'bm25 gap' else 1.7, zorder=5 if signal == 'bm25 gap' else 4)
            label = dict((s_, n) for s_, n, _ in SYSTEMS)[signal]
            if noise and label in noise.get(key, {}):
                band = [(a, sd) for a, sd in zip(noise[key][label]['abstention'], noise[key][label]['sd']) if sd is not None and f(a) is not None]
                xs_band = [a for a, _ in band]
                lower = [f(a) * mid - sd for a, sd in band]
                upper = [f(a) * mid + sd for a, sd in band]
                ax.fill_between(xs_band, lower, upper, color=colour, alpha=0.06, linewidth=0, zorder=1)
                for edge in (lower, upper):
                    ax.plot(xs_band, edge, color=colour, linewidth=0.7, alpha=0.75, linestyle=(0, (3, 2)), zorder=2)
        for r in shown:
            if r['run'] in FULL_LABELLED:
                offset, align = FULL_LABELLED[r['run']]
                if float(r[key]) < 0.3 and r['run'] == 'milgro-cd26-dense':
                    offset = (offset[0], -offset[1])
                ax.annotate(r['run'], (float(r['abstention']), float(r[key])), textcoords='offset points', xytext=offset, ha=align, va='center', fontsize=7.4, color=TEXT, arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=0.7, shrinkA=2, shrinkB=3), zorder=6)
        style(ax, name)
        ax.set_xlim(0, 0.95)
        ax.set_ylim(0, None)
        ax.axvspan(0, 0.3, color='#f4f4f4', linewidth=0, zorder=0)
    for ax in axes[1]:
        ax.set_xlabel('Abstention', color=TEXT, fontsize=9.5)
    handles = [
        Line2D([], [], color=DOTS, linestyle='none', marker='o', markersize=4.5, label='Published run (31 topics, Table 1 of the overview)'),
        Line2D([], [], color=PUBLISHED, linewidth=1.8, label='Published frontier: best published run, or mix of two, at each abstention'),
    ] + [Line2D([], [], color=c, linewidth=2.4 if sig == 'bm25 gap' else 1.7, label=f'{n} topic gate + mix question gate: best of its own settings at each abstention, estimated on 31 topics (× median 31/6 ratio)') for sig, n, c in SYSTEMS] + [
        Patch(facecolor='#f4f4f4', label='Abstention under .3: the 31/6 ratio was measured on runs abstaining over .3, so the estimate here is an extrapolation'),
    ]
    note = []
    if noise:
        handles.insert(5, Patch(facecolor=SYSTEMS[0][2], alpha=0.12, edgecolor=SYSTEMS[0][2], linestyle=(0, (3, 2)), label='Shading between dashed edges, in each line\'s colour: ± one standard deviation of that line from resampling the 6 tuning topics (see below)'))
        note = ['How the noise was calculated. The 6 tuning topics were resampled with replacement 2,000 times (a bootstrap over topics). In each resample every setting was rescored from per-topic sums of the official',
                'scorer\'s per-question-day scores, each line was redrawn through the same settings it uses on all 6 topics, and scaled by the median 31/6 ratio. The shading is ± one standard deviation of those',
                '2,000 lines at each abstention: on RR′ about ±.025 at .3, ±.06 at .8 and ±.04 at .95. It leaves out the spread of the 31/6 ratio (about ±.02), the published runs\' own noise and the gain from',
                'choosing the settings on these topics. The three lines\' gaps to each other are much less noisy (about ±.002 to .01), because a topic that is easy or hard moves all three lines together.',
                'Mix top-3\'s shading stops short of .95 because it reaches that abstention in fewer than 90% of resamples.']
    top_in, bottom_in = 0.42 + 0.25 * len(handles) + 0.15, 0.75 + (0.3 + 0.19 * len(note) if note else 0.0)
    height = top_in + bottom_in + 7.0
    fig.set_size_inches(12, height)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 1 - 0.42 / height), ncol=1, frameon=False, fontsize=8.6, labelcolor=TEXT, handlelength=2.4)
    y = bottom_in - 0.66
    for line in note:
        fig.text(0.01, y / height, line, fontsize=8.2, color=TEXT, va='top')
        y -= 0.19
    fig.subplots_adjust(left=0.06, right=0.98, top=1 - top_in / height, bottom=bottom_in / height, hspace=0.26, wspace=0.16)
    fig.savefig(out, facecolor='white')
    plt.close(fig)


def systems_table(published: list[dict], best: dict[int, list[dict]], offsets: dict) -> None:
    print('\nsystems: abstention | published frontier | ' + ' | '.join(n for _, n, _ in SYSTEMS) + '  (estimated 31, lead over published)')
    for key, name, depth in panels_for(best):
        mid = statistics.median(ratios(offsets, depth)[key])
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        fs = [envelope([(float(r['abstention']), float(r[key])) for r in system_rows(best[depth], sig)]) for sig, _, _ in SYSTEMS]
        print(name)
        for a in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95]:
            p = pub(a)
            print(f'  {a:.3f} | {p:.3f} | ' + ' | '.join(f'{f(a) * mid:.3f} ({f(a) * mid - p:+.3f})' for f in fs))


def full_range_table(published: list[dict], best: dict[int, list[dict]], offsets: dict) -> None:
    print('\nfull range: abstention | published frontier | our best frontier estimated 31 (range) | lead')
    for key, name, depth in panels_for(best):
        factors = ratios(offsets, depth)[key]
        lo, mid, hi = min(factors), statistics.median(factors), max(factors)
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        ours = envelope([(float(r['abstention']), float(r[key])) for r in best[depth]])
        print(name)
        for a in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] + LEVELS[:-1] + [0.925, 0.95]:
            p, o = pub(a), ours(a)
            print(f"  {a:.3f} | {p:.3f} | {'-' if o is None else f'{o * mid:.3f} ({o * lo:.3f}-{o * hi:.3f})'} | {'-' if o is None else f'{o * mid - p:+.3f}'}")


def table(published: list[dict], rule: list[dict], joint: list[dict], factors: dict, depth: int | str) -> None:
    print(f'\n{depth_name(depth)}; ratios 31/6 from our gated runs: ' + ', '.join(f"{k} {min(v):.3f}-{max(v):.3f} (median {statistics.median(v):.3f}, n={len(v)})" for k, v in factors.items()))
    for key, name, _ in MEASURES:
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        rule_f = envelope([(float(r['abstention']), float(r[key])) for r in rule])
        joint_f = envelope([(float(r['abstention']), float(r[key])) for r in joint])
        floor = min(float(r['abstention']) for r in rule)
        lo, mid, hi = min(factors[key]), statistics.median(factors[key]), max(factors[key])
        print(f'{name}: abstention | published frontier | ours as scored (6 topics) | ours estimated 31 (range) | joint frontier estimated 31')
        for a in LEVELS:
            raw = rule_f(a) if a >= floor - 1e-9 else None
            j = joint_f(a)
            est = '-' if raw is None else f'{raw * mid:.3f} ({raw * lo:.3f}-{raw * hi:.3f})'
            print(f"  {a:.2f} | {pub(a):.3f} | {'-' if raw is None else f'{raw:.3f}'} | {est} | {'-' if j is None else f'{j * mid:.3f}'}")
        print(f'  published gated runs, nearest:')
        for r in sorted(published, key=lambda r: float(r['abstention'])):
            a = float(r['abstention'])
            if 0.55 <= a <= 0.97:
                raw = rule_f(a) if a >= floor - 1e-9 else None
                print(f"    {r['run']:<22} {a:.3f} {float(r[key]):.3f} | ours est {'-' if raw is None else f'{raw * mid:.3f} ({raw * lo:.3f}-{raw * hi:.3f})'}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare our history-only gates, scored with the official qrels on the 6 test tuning topics, with the published runs of Table 1 of the track overview; our scores are also scaled to an estimate on all 31 topics using how our earlier gated test runs scored on all 31 against the same 6')
    parser.add_argument('--published', type=Path, default=Path('docs/tuning_results/published_table1.csv'))
    parser.add_argument('--sweeps', type=Path, nargs='+', default=[Path('docs/tuning_results/gate_sweep_history_joint_official_d3_jevorder.csv'), Path('docs/tuning_results/gate_sweep_history_joint_official_d1_jevorder.csv')], help='official-qrels joint sweeps, one per depth, named with _d<depth> in the stem, or with docgate for a per-document gate sweep (gate_sweep --doc-gate)')
    parser.add_argument('--rule-base', default=RULE_BASE, help='the topic gate of our chosen design, as it appears in the sweep\'s base column')
    parser.add_argument('--offsets', type=Path, default=Path('docs/tuning_results/subset_offsets_official.json'))
    parser.add_argument('--out', type=Path, default=Path('docs/figures'))
    parser.add_argument('--systems', action='store_true', help='with --full-range, plot the three topic-gate systems (BM25 gap, mix top-3, JEV top-3), each at the best of its own settings, as gating_vs_published_systems.png, instead of the all-settings frontier')
    parser.add_argument('--noise', type=Path, default=Path('docs/tuning_results/frontier_bootstrap.json'), help='with --systems, shade each line by ± one standard deviation from this bootstrap over topics (frontier_bootstrap), if it exists')
    parser.add_argument('--full-range', nargs='*', type=Path, help='instead, plot our best frontier (every setting of these official-qrels sweeps plus --sweeps, pooled by depth) against the published frontier from abstention 0 to .95, as gating_vs_published_full.png')
    args = parser.parse_args()
    published = list(csv.DictReader(open(args.published)))
    offsets = json.load(open(args.offsets))
    if args.full_range is not None:
        best: dict[int, list[dict]] = {}
        for path in list(args.sweeps) + list(args.full_range):
            best.setdefault(depth_of(path), []).extend({**r, 'warmup': 'silent' if 'silent' in path.stem else 'open'} for r in read_sweep(path))
        suffix = '_docgate' if 'doc' in best else ''
        if args.systems:
            systems_table(published, best, offsets)
            noise = json.load(open(args.noise))['bands'] if args.noise.exists() else None
            systems_figure(published, best, offsets, args.out / f'gating_vs_published_systems{suffix}.png', noise)
            print(f'\nwrote gating_vs_published_systems{suffix}.png to {args.out}')
            return
        full_range_table(published, best, offsets)
        full_range_figure(published, best, offsets, args.out / f'gating_vs_published_full{suffix}.png')
        print(f'\nwrote gating_vs_published_full{suffix}.png to {args.out}')
        return
    for path in args.sweeps:
        depth = depth_of(path)
        rows = read_sweep(path)
        rule = [r for r in rows if r['base'] == args.rule_base]
        factors = ratios(offsets, depth)
        table(published, rule, rows, factors, depth)
        figure(published, rule, rows, factors, depth, args.out / f'gating_vs_published_{file_tag(depth)}.png', args.rule_base)
    print(f'\nwrote ' + ', '.join(f'gating_vs_published_{file_tag(depth_of(p))}.png' for p in args.sweeps) + f' to {args.out}')


if __name__ == '__main__':
    main()
