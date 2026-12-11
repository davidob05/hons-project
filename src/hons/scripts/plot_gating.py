import argparse
import collections
import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from hons.scripts.gate_frontier import curve

TEXT = '#191919'
MUTED = '#666666'
GRID = '#e6e6e6'
CONTEXT = '#d4d4d4'
BLUE = '#257de0'
ORANGE = '#f47230'
MEASURES = [('rr', "RR′"), ('ap', "AP′"), ('ndcg', "NDCG′"), ('rbp', "RBP′ (p = 0.8)")]
CHOSEN_BASE = 'bm25 gap:quantile:0.5'
CHOSEN = ('question', CHOSEN_BASE, 'mix:lq', 'quantile')
DESIGNS = [
    ('Chosen: BM25 gap topic gate (history quantile 0.5), then mix question gate (history quantile)', CHOSEN, BLUE, 2.4),
    ('BM25 gap topic gate only (history quantile)', ('topic', 'none', 'bm25 gap', 'quantile'), '#6a4ce2', 1.6),
    ('Mix question gate only (history quantile)', ('question', 'open', 'mix:lq', 'quantile'), '#f2a600', 1.6),
    ('First design: BM25 history topic gate, then monoT5 history question gate', ('question', 'bm25 best:quantile:0.8', 't5:q', 'quantile'), '#ee7fac', 1.6),
]
TOPIC_SIGNALS = [('jev:lq top3 pairs', 'JEV', '#00b894'), ('mix:lq top3 pairs', 'mix', '#ec4647'), ('bm25 gap', 'BM25 gap', '#6a4ce2')]
SHORT = {signal: short for signal, short, _ in TOPIC_SIGNALS}
JOINT_LABEL = 'Joint frontier: best topic gate (signal and quantile) and mix question quantile at each abstention'
TOPIC_GATES = [
    ("JEV, mean of the topic's 3 best pairs, history quantile", ('topic', 'none', 'jev:lq top3 pairs', 'quantile'), '#00b894', 1.6, '-'),
    ("JEV, the topic's best pair, history quantile", ('topic', 'none', 'jev:lq best pair', 'quantile'), '#f2a600', 1.6, '-'),
    ("Mix (mean of JEV and monoT5), mean of the 3 best pairs, history quantile", ('topic', 'none', 'mix:lq top3 pairs', 'quantile'), '#ec4647', 1.6, '-'),
    ("monoT5, mean of the 3 best pairs, history quantile", ('topic', 'none', 't5:lq top3 pairs', 'quantile'), '#008a17', 1.6, '-'),
    ("BM25 gap of the topic search, history quantile (the chosen design's topic gate)", ('topic', 'none', 'bm25 gap', 'quantile'), '#6a4ce2', 2.4, '-'),
    ("BM25 gap of the topic search, MAD", ('topic', 'none', 'bm25 gap', 'mad'), '#6a4ce2', 1.6, (0, (4, 2))),
    ("BM25 best score of the topic search, history quantile (the first design's topic gate)", ('topic', 'none', 'bm25 best', 'quantile'), '#ee7fac', 1.6, '-'),
]
LEVELS = [0.75, 0.80, 0.85, 0.90, 0.95]
FULL_LEVELS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
TABLE_QUANTILES = ['open', '0.3', '0.5', '0.6', '0.7', '0.8', '0.9']
XLABEL = 'Abstention'
SETTING = {
    'scope': '8 topics',
    'protocol': 'Tuning protocol: 8 topics, all 1,093 days, unjudged days quiet.',
    'docs': 'Order: question BM25 + monoT5 + JEV, top 3.',
    'docs_key': 'every setting returns the top 3 in question BM25 + monoT5 + JEV order',
    'chosen_q': '0.5',
    'low': 0.70,
    'suffix': '',
}
OFFICIAL = {
    'scope': '6 test tuning topics, official qrels',
    'protocol': 'Official protocol: 6 test tuning topics, judged question-days only, official qrels and scorer.',
    'docs': 'Per-document gate: shortlisted documents that pass the question bar, up to 5, in question BM25 + monoT5 + JEV order; gates with no per-document bar return the top document.',
    'docs_key': 'each setting returns every shortlisted document that passes the question bar, up to 5, in question BM25 + monoT5 + JEV order',
    'chosen_q': '0.6',
    'low': 0.60,
    'suffix': '_official',
}
OFFICIAL_LEVELS = [0.65, 0.70, 0.80, 0.85, 0.90]
PREVIOUS_KEY = ('question', 'bm25 gap:quantile:0.5', 'mix:lq', 'quantile')
PREVIOUS_LABEL = 'Previous best on the old judgments: BM25 gap topic gate (history quantile 0.5), mix question gate, top 3 (8 topics, topic-file judgments, unjudged days quiet)'
PREVIOUS: dict = {}
OFFICIAL_FULL_LEVELS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
OFFICIAL_TABLE_QUANTILES = ['0.3', '0.5', '0.6', '0.7', '0.8', '0.9', '0.95']


def use_official() -> None:
    global CHOSEN_BASE, CHOSEN, LEVELS, FULL_LEVELS, TABLE_QUANTILES
    SETTING.update(OFFICIAL)
    CHOSEN_BASE = f"bm25 gap:quantile:{SETTING['chosen_q']}"
    CHOSEN = ('question', CHOSEN_BASE, 'mix:lq', 'quantile')
    DESIGNS[0] = (f"Chosen: BM25 gap topic gate (history quantile {SETTING['chosen_q']}), then per-document mix question gate (history quantile)", CHOSEN, BLUE, 2.4)
    LEVELS, FULL_LEVELS, TABLE_QUANTILES = OFFICIAL_LEVELS, OFFICIAL_FULL_LEVELS, OFFICIAL_TABLE_QUANTILES


def style(ax, title: str, low: float = 0.70) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.set_title(title, color=TEXT, fontsize=11, loc='left')
    if low < 0.5:
        ax.set_xlim(low - 0.01, 0.96)
        ax.set_xticks([round(0.1 * i, 1) for i in range(int(round(low * 10)), 10)] + [0.95])
        ax.set_xticklabels([f'{round(0.1 * i, 1):g}' for i in range(int(round(low * 10)), 10)] + [''])
    else:
        ax.set_xlim(low, 0.955)
        ax.set_xticks([round(low + 0.05 * i, 2) for i in range(int(round((0.95 - low) / 0.05)) + 1)])


def panels(title: str):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=180)
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, ha='left')
    for ax in axes[1]:
        ax.set_xlabel(XLABEL, color=TEXT, fontsize=9.5)
    return fig, [ax for row in axes for ax in row]


def finish(fig, handles: list, note: str, out: Path, legend_rows: int, key: list[tuple[list[str], list[str]]] | None = None) -> None:
    blocks = [(textwrap.wrap(' '.join(h), 175), l) for h, l in key or []]
    notes = textwrap.wrap(note, 200)
    base = 9.0
    extra = 0.15 * (len(notes) - 1) + (0.0 if not blocks else 0.62 - 0.3 + sum(0.19 * len(h) + (0.12 + 0.19 * len(l) if l else 0.0) + 0.12 for h, l in blocks) - 0.12)
    height = base + extra
    fig.set_size_inches(12, height)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 1 - base * 0.045 / height), ncol=1, frameon=False, fontsize=8.8, labelcolor=TEXT, handlelength=2.4)
    bottom = base * 0.07 + extra
    y = bottom - 0.62
    for header, lines in blocks:
        for line in header:
            fig.text(0.01, y / height, line, fontsize=8.4, color=TEXT, va='top')
            y -= 0.19
        if lines:
            y -= 0.12
        for line in lines:
            fig.text(0.02, y / height, line, fontsize=8.0, color=TEXT, va='top', family='DejaVu Sans Mono')
            y -= 0.19
        y -= 0.12
    fig.text(0.01, base * 0.008 / height, '\n'.join(notes), fontsize=7.8, color=MUTED, va='bottom', linespacing=1.4)
    top = base * (0.085 + 0.022 * legend_rows)
    fig.subplots_adjust(left=0.06, right=0.98, top=1 - top / height, bottom=bottom / height, hspace=0.28, wspace=0.16)
    fig.savefig(out, facecolor='white')
    plt.close(fig)


def setting_text(row: dict) -> str:
    q = 'question gate open' if row['param'] == 'open' else f"question gate q {float(row['param']):g}"
    if row['base'] == 'open':
        return f'no topic gate, {q}'
    signal, param = row['base'].split(':quantile:')
    return f"{ {'jev:lq top3 pairs': 'JEV top-3', 'mix:lq top3 pairs': 'mix top-3'}.get(signal, SHORT[signal])} topic gate at quantile {float(param):g}, {q}"


def joint_key(joint: 'Joint', levels: list[float], extra: list[str]) -> list[tuple[list[str], list[str]]]:
    header = extra + [
        'Joint frontier (orange, dashed): at each abstention, the highest score of any one setting in the joint sweep: topic gate (none, or BM25 gap, mix top-3 or JEV top-3',
        'at history quantile 0.05 to 0.95) with the mix question gate at history quantile q. It is picked in hindsight, so no single system follows it: it changes setting',
        f"about {len(joint.pareto('rr'))} times along RR′. The setting it uses at each marked abstention ({SETTING['docs_key']}):",
    ]
    lines = []
    for a in levels:
        r = joint.setting('rr', a)
        lines.append(f"abstention {a:.2f}:  {setting_text(r)}  (abstains {float(r['abstention']):.3f}, RR′ {float(r['rr']):.3f}, AP′ {float(r['ap']):.3f}, NDCG′ {float(r['ndcg']):.3f}, RBP′ {float(r['rbp']):.3f})")
    return [(header, lines)]


def span(start: float, high: float = 0.95) -> list[float]:
    return [start + i * 0.0025 for i in range(int((high - start) / 0.0025) + 1)]


def topic_signal(base: str) -> str:
    return 'open' if base == 'open' else base.split(':quantile:')[0]


class Joint:
    def __init__(self, rows: list[dict]):
        seen = set()
        self.rows = []
        for r in rows:
            if (r['base'], r['param']) not in seen:
                seen.add((r['base'], r['param']))
                self.rows.append(r)
        by_base = collections.defaultdict(list)
        for r in self.rows:
            by_base[r['base']].append(r)
        self.bases = sorted(by_base)
        self.floor = {base: min(float(r['abstention']) for r in rs) for base, rs in by_base.items()}
        self.lowest = min(self.floor.values())
        self.functions = {m: {base: curve([(float(r['abstention']), float(r[m])) for r in rs]) for base, rs in by_base.items()} for m, _ in MEASURES}

    def value(self, measure: str, a: float, signal: str | None = None) -> float | None:
        values = [f(a) for base, f in self.functions[measure].items()
                  if (signal is None or topic_signal(base) in (signal, 'open')) and a >= self.floor[base] - 1e-9 and f(a) is not None]
        return max(values) if values else None

    def low(self, signal: str | None = None) -> float:
        return min(floor for base, floor in self.floor.items() if signal is None or topic_signal(base) in (signal, 'open'))

    def pareto(self, measure: str) -> list[dict]:
        kept, best = [], float('-inf')
        for r in sorted(self.rows, key=lambda r: (-float(r['abstention']), -float(r[measure]))):
            if float(r[measure]) > best + 1e-12:
                kept.append(r)
                best = float(r[measure])
        return kept

    def setting(self, measure: str, a: float) -> dict:
        return min(self.pareto(measure), key=lambda r: (abs(float(r['abstention']) - a), -float(r[measure])))

    @staticmethod
    def label(row: dict) -> str:
        q = 'open' if row['param'] == 'open' else f"q {float(row['param']):g}"
        if row['base'] == 'open':
            return f'no topic gate, {q}'
        signal, param = row['base'].split(':quantile:')
        return f'{SHORT[signal]} {float(param):g}, {q}'


def read_points(paths: list[Path]) -> tuple[dict, list[dict]]:
    rows, seen = [], set()
    for path in paths:
        for r in csv.DictReader(open(path)):
            if r['rule'] == 'fixed' or ':fixed:' in r['base']:
                continue
            key = (r['stage'], r['base'], r['signal'], r['rule'], r['param'])
            if key not in seen:
                seen.add(key)
                rows.append(r)
    points = collections.defaultdict(lambda: {m: [] for m, _ in MEASURES})
    for r in rows:
        for m, _ in MEASURES:
            points[(r['stage'], r['base'], r['signal'], r['rule'])][m].append((float(r['abstention']), float(r[m])))
    return points, rows


def draw_previous(ax, m: str, low: float) -> None:
    if PREVIOUS:
        f = curve(PREVIOUS[m])
        grid = span(max(low, min(a for a, _ in PREVIOUS[m])))
        ax.plot(grid, [f(a) for a in grid], color=BLUE, alpha=0.3, linewidth=3.2, solid_capstyle='round', zorder=1)


def previous_handles() -> list:
    return [Line2D([], [], color=BLUE, alpha=0.3, linewidth=3.2, label=PREVIOUS_LABEL)] if PREVIOUS else []


def frontier_figure(points: dict, joint: Joint, out: Path, low: float) -> None:
    fig, axes = panels(f"Gate designs at matched abstention, {SETTING['scope']} (history and within-day gates only)")
    for ax, (m, name) in zip(axes, MEASURES):
        for label, key, colour, width in DESIGNS:
            f = curve(points[key][m])
            start = max(low, min(a for a, _ in points[key][m]))
            grid = span(start)
            ax.plot(grid, [f(a) for a in grid], color=colour, linewidth=width, solid_capstyle='round', zorder=3 if key == CHOSEN else 2)
            marks = [a for a in LEVELS if a >= start - 1e-9]
            ax.plot(marks, [f(a) for a in marks], linestyle='none', marker='o', markersize=5, color=colour, markeredgecolor='white', markeredgewidth=1, zorder=4)
        grid = span(max(low, joint.lowest))
        ax.plot(grid, [joint.value(m, a) for a in grid], color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), zorder=5)
        draw_previous(ax, m, low)
        style(ax, name, low)
    handles = [Line2D([], [], color=c, linewidth=w, label=l) for l, _, c, w in DESIGNS]
    handles.insert(1, Line2D([], [], color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), label=JOINT_LABEL))
    handles += previous_handles()
    levels = [low] + LEVELS if low >= 0.5 else [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
    key = joint_key(joint, levels, ['What "best" means. Each design curve is one fixed design with only its own quantile moving: its best score at that abstention or higher.'])
    finish(fig, handles, f"Dots mark abstention {', '.join(f'{a:g}' for a in LEVELS)}. No fixed cuts. Open warm-up. {SETTING['docs']} {SETTING['protocol']}", out, len(handles), key)


def topic_figure(points: dict, out: Path, low: float) -> None:
    fig, axes = panels(f"Topic gates on their own (every question of a topic speaks when its topic does), {SETTING['scope']}")
    for ax, (m, name) in zip(axes, MEASURES):
        for label, key, colour, width, dash in TOPIC_GATES:
            f = curve(points[key][m])
            grid = span(max(low, min(a for a, _ in points[key][m])))
            ax.plot(grid, [f(a) for a in grid], color=colour, linewidth=width, linestyle=dash, solid_capstyle='round', zorder=3 if width > 2 else 2)
        style(ax, name, low)
    handles = [Line2D([], [], color=c, linewidth=w, linestyle=d, label=l) for l, _, c, w, d in TOPIC_GATES]
    key = [(['"Best pair" and "3 best pairs" are not picked in hindsight: they are the highest-scoring (document, question) pair in that topic-day\'s shortlist, or the mean of its 3 highest.',
            'Each curve is one topic gate with only its own quantile (or MAD multiple) moving: its best score at that abstention or higher. No curve mixes settings or signals.'], [])]
    docs = 'Each speaking question returns its top document in question BM25 + monoT5 + JEV order.' if SETTING['suffix'] else SETTING['docs']
    finish(fig, handles, f"A history quantile fires when the topic beats that share of its own last 60 days; MAD when it is that many robust deviations above their median. No fixed cuts. {docs} {SETTING['protocol']}", out, len(TOPIC_GATES), key)


def operating_figure(rows: list[dict], out: Path) -> None:
    chosen = [r for r in rows if (r['stage'], r['base'], r['signal'], r['rule']) == CHOSEN]
    top = max(float(q) for q in TABLE_QUANTILES if q != 'open')
    series = sorted((r for r in chosen if r['param'] != 'open' and float(r['param']) <= top + 1e-9), key=lambda r: float(r['abstention']))
    if 'open' in TABLE_QUANTILES:
        series = [next(r for r in chosen if r['param'] == 'open')] + series
    named = {('open' if r['param'] == 'open' else f"{float(r['param']):g}"): r for r in series}
    labelled = [named[q] for q in TABLE_QUANTILES]
    fig, axes = panels(f"The chosen design along its question quantile, {SETTING['scope']}")
    for ax, (m, name) in zip(axes, MEASURES):
        ax.plot([float(r['abstention']) for r in series], [float(r[m]) for r in series], color=BLUE, linewidth=2, solid_capstyle='round', zorder=2)
        ax.plot([float(r['abstention']) for r in labelled], [float(r[m]) for r in labelled], linestyle='none', marker='o', markersize=5.5, color=BLUE, markeredgecolor='white', markeredgewidth=1, zorder=3)
        for q, r in zip(TABLE_QUANTILES, labelled):
            ax.annotate('open' if q == 'open' else f'q {q}', (float(r['abstention']), float(r[m])), textcoords='offset points', xytext=(6, 4), ha='left', fontsize=8, color=TEXT)
        style(ax, name, 0.45 if not SETTING['suffix'] else 0.4)
    handles = [Line2D([], [], color=BLUE, linewidth=2, marker='o', markersize=5.5, markeredgecolor='white', label=f"Chosen design: BM25 gap topic gate at history quantile {SETTING['chosen_q']}, {'per-document ' if SETTING['suffix'] else ''}mix question gate at history quantile q")]
    finish(fig, handles, f"Labelled dots are the rows of the quantile table; the line runs through every quantile swept. Noise is in the table. {SETTING['protocol']}", out, 1)


def joint_figure(joint: Joint, out: Path, low: float, levels: list[float]) -> None:
    fig, axes = panels(f"Varying the topic gate and the question quantile together, {SETTING['scope']} (history quantiles only)")
    for ax, (m, name) in zip(axes, MEASURES):
        for base in joint.bases:
            if base == CHOSEN_BASE:
                continue
            grid = span(max(low, joint.floor[base]))
            ax.plot(grid, [joint.functions[m][base](a) for a in grid], color=CONTEXT, linewidth=0.8, zorder=1)
        for signal, _, colour in TOPIC_SIGNALS:
            grid = span(max(low, joint.low(signal)))
            ax.plot(grid, [joint.value(m, a, signal) for a in grid], color=colour, linewidth=1.4, zorder=2)
        grid = span(max(low, joint.floor[CHOSEN_BASE]))
        ax.plot(grid, [joint.functions[m][CHOSEN_BASE](a) for a in grid], color=BLUE, linewidth=2, zorder=3)
        grid = span(max(low, joint.lowest))
        ax.plot(grid, [joint.value(m, a) for a in grid], color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), zorder=4)
        for a in levels:
            r = joint.setting(m, a)
            x, y = float(r['abstention']), float(r[m])
            ax.plot([x], [y], marker='o', markersize=5.5, color=ORANGE, markeredgecolor='white', markeredgewidth=1, zorder=5)
            if a == levels[-1]:
                offset, align = (-8, 9), 'right'
            elif low < 0.5 and a >= 0.8:
                offset, align = (-9, -12), 'right'
            else:
                offset, align = (5, 5), 'left'
            ax.annotate(Joint.label(r), (x, y), textcoords='offset points', xytext=offset, ha=align, fontsize=7.6, color=TEXT)
        draw_previous(ax, m, low)
        style(ax, name, low)
    handles = [Line2D([], [], color=CONTEXT, linewidth=0.8, label='One topic gate (signal and history quantile 0.05 to 0.95, or none) through every question quantile')]
    handles += [Line2D([], [], color=colour, linewidth=1.4, label=f'Best with the {short} topic signal') for _, short, colour in TOPIC_SIGNALS]
    handles += [Line2D([], [], color=BLUE, linewidth=2, label=f"Chosen design: BM25 gap topic gate at history quantile {SETTING['chosen_q']}"),
                Line2D([], [], color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), label=JOINT_LABEL)]
    handles += previous_handles()
    key = joint_key(joint, levels, ['What "best" means. "Best with the X topic signal": at each abstention, the highest score of any setting whose topic gate uses that signal (or none), picked in hindsight.',
                                    'Grey lines are single settings (one topic gate, its question quantile moving), each at its best score at that abstention or higher.'])
    finish(fig, handles, 'Dots are the Pareto-optimal setting closest to abstention ' + ', '.join(f'{a:g}' for a in levels) + f" (per measure), labelled topic signal and quantile, question quantile. {SETTING['protocol']}", out, len(handles), key)


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot the gating results of the supervisor document on RR′, AP′, NDCG′ and RBP′, leaving out every fixed cut: the gate designs at matched abstention with the joint frontier, the topic gates alone, the chosen design along its question quantile, and the joint topic quantile by question quantile sweep')
    parser.add_argument('--sweep', type=Path, nargs='+', default=[Path('docs/tuning_results/gate_sweep_history_8_jevorder.csv'), Path('docs/tuning_results/gate_sweep_history_joint_8_jevorder.csv')], help='gate sweeps; fixed-cut rows are dropped and the first file wins on repeated settings')
    parser.add_argument('--joint', type=Path, nargs='+', default=[Path('docs/tuning_results/gate_sweep_history_joint_8_jevorder.csv'), Path('docs/tuning_results/gate_sweep_history_8_jevorder.csv')], help='topic quantile by mix question quantile sweeps; only mix:lq quantile rows on history topic gates are used')
    parser.add_argument('--out', type=Path, default=Path('docs/figures'))
    parser.add_argument('--official', action='store_true', help='label the figures for the official protocol (6 test tuning topics, official qrels, per-document gate), use BM25 gap 0.6 as the chosen topic gate, and add _official to the file names')
    parser.add_argument('--previous', type=Path, help="sweep holding the previous best design (BM25 gap 0.5 + mix quantile) scored on the old judgments, drawn as a translucent line on the frontier figures, for example docs/tuning_results/gate_sweep_history_joint_8_jevorder.csv")
    parser.add_argument('--table', action='store_true', help='print the joint frontier and its best settings per measure at each abstention level instead of plotting')
    args = parser.parse_args()
    if args.official:
        use_official()
    points, rows = read_points(args.sweep)
    if args.previous:
        PREVIOUS.update(read_points([args.previous])[0][PREVIOUS_KEY])
    joint_rows = [r for path in args.joint if path.exists() for r in csv.DictReader(open(path))
                  if r['stage'] == 'question' and r['signal'] == 'mix:lq' and r['rule'] == 'quantile' and (r['base'] == 'open' or topic_signal(r['base']) in SHORT)]
    joint = Joint(joint_rows)
    if args.table:
        floor = min(a for a, _ in points[CHOSEN]['rr'])
        for m, name in MEASURES:
            chosen = curve(points[CHOSEN][m])
            print(f'{name}:')
            for a in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] + LEVELS:
                r = joint.setting(m, a)
                f = chosen(a) if a >= floor - 1e-9 else None
                per = '  '.join(f"{short} {'-' if joint.value(m, a, s) is None else format(joint.value(m, a, s), '.3f')}" for s, short, _ in TOPIC_SIGNALS)
                print(f"  {a:.2f}  frontier {joint.value(m, a):.3f}  chosen {'-' if f is None else f'{f:.3f}'}  {per}  best setting {Joint.label(r)} (abstention {float(r['abstention']):.3f}, {float(r[m]):.3f})")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    x = SETTING['suffix']
    frontier_figure(points, joint, args.out / f'gating_frontier{x}.png', SETTING['low'])
    frontier_figure(points, joint, args.out / f'gating_frontier_full{x}.png', 0.0)
    topic_figure(points, args.out / f'gating_topic_gates{x}.png', 0.0)
    operating_figure(rows, args.out / f'gating_operating_point{x}.png')
    joint_figure(joint, args.out / f'gating_joint_frontier{x}.png', SETTING['low'], LEVELS)
    joint_figure(joint, args.out / f'gating_joint_frontier_full{x}.png', 0.0, FULL_LEVELS)
    print(f'wrote gating_frontier{x}.png, gating_frontier_full{x}.png, gating_topic_gates{x}.png, gating_operating_point{x}.png, gating_joint_frontier{x}.png and gating_joint_frontier_full{x}.png to {args.out}')


if __name__ == '__main__':
    main()
