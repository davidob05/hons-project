import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

MEASURES = [('rr', 'RR′'), ('ap', 'AP′'), ('ndcg', 'NDCG′'), ('rbp', 'RBP′')]
VARIANTS = [
    ('', 'Current scores (windowed JEV, monoT5)', '#257de0', 'o'),
    ('_jd', 'JEV on whole documents', '#f47230', 's'),
    ('_jq', 'JEV, question-specific query', '#00b894', '^'),
    ('_jqd', 'JEV, question-specific query, whole documents', '#f2a600', 'D'),
    ('_t10k', 'monoT5-10k', '#ee7fac', 'v'),
    ('_t10kq', 'monoT5-10k, question only', '#008a17', 'P'),
    ('_jd_t10k', 'JEV on whole documents + monoT5-10k', '#6a4ce2', 'X'),
    ('_jqd_t10k', 'JEV, question-specific query, whole documents + monoT5-10k', '#ec4647', '*'),
]
DESIGNS = [('designa', 'mix:lq', 'Design A (mean of the two probabilities, own history)'),
           ('andfloor', 'and:lq', 'and + floor (both models beat their own history, topic floor)')]
LEVELS = [round(0.30 + 0.01 * i, 2) for i in range(68)]
SURFACE, INK, MUTED, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'


def frontier(rows: list[dict], measure: str) -> list[float | None]:
    out = []
    for level in LEVELS:
        values = [float(r[measure]) for r in rows if float(r['abstention']) >= level - 1e-12]
        out.append(max(values) if values else None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot the frontier (best setting at or above each abstention level) of every gate sweep, one panel per measure and design, and write the plotted values as a table')
    parser.add_argument('--results', type=Path, default=Path('docs/tuning_results'))
    parser.add_argument('--out', type=Path, default=Path('docs/figures/frontiers_by_score.png'))
    args = parser.parse_args()

    curves = {}
    for design, signal, _ in DESIGNS:
        for suffix, _, _, _ in VARIANTS:
            path = args.results / f'gate_sweep_{design}{suffix}_full_official.csv'
            if not path.exists():
                continue
            rows = [r for r in csv.DictReader(open(path)) if r['signal'] == signal]
            curves[(design, suffix)] = {m: frontier(rows, m) for m, _ in MEASURES}

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'text.color': INK, 'axes.titlesize': 10, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), sharex=True, facecolor=SURFACE)
    for col, (measure, name) in enumerate(MEASURES):
        lows = [v for c in curves.values() for v in c[measure] if v is not None]
        top, bottom = max(lows), min(v for c in curves.values() for v, l in zip(c[measure], LEVELS) if v is not None and l <= 0.95)
        for row, (design, _, title) in enumerate(DESIGNS):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if row == 1 and ('designa', '') in curves:
                ref = curves[('designa', '')][measure]
                ax.plot(LEVELS, [v if v is not None else float('nan') for v in ref], color='#9c9c9c', linewidth=1.5, linestyle='--',
                        label='Design A, current scores (reference)')
            for suffix, label, color, marker in VARIANTS:
                if (design, suffix) not in curves:
                    continue
                ys = [v if v is not None else float('nan') for v in curves[(design, suffix)][measure]]
                ax.plot(LEVELS, ys, color=color, linewidth=2 if suffix == '' else 1.4, marker=marker, markersize=4.5, markevery=5,
                        markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, zorder=3 if suffix == '' else 2)
            ax.set_ylim(bottom - 0.01, top + 0.01)
            ax.set_xlim(0.30, 0.97)
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(('Design A' if design == 'designa' else 'and + floor') + f'\n{name} (best at this abstention or above)')
            else:
                ax.set_ylabel(f'{name}')
            if row == 1:
                ax.set_xlabel('Abstention on quiet question-days (at least)')
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Frontier of every gate sweep: best score at each abstention level or above, 6 tuning topics, official qrels\n'
                 'Top row: design A. Bottom row: and + floor, with design A on the current scores dashed for reference.', fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, facecolor=SURFACE)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), sharex=True, sharey=True, facecolor=SURFACE)
    base = curves.get(('designa', ''))
    for col, (measure, name) in enumerate(MEASURES):
        for row, (design, _, title) in enumerate(DESIGNS):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.axhline(0, color='#9c9c9c', linewidth=1.5, linestyle='--', label='Design A, current scores (zero line)')
            for suffix, label, color, marker in VARIANTS:
                if (design, suffix) not in curves or base is None:
                    continue
                ys = [float('nan') if v is None or b is None else v - b for v, b in zip(curves[(design, suffix)][measure], base[measure])]
                ax.plot(LEVELS, ys, color=color, linewidth=2 if suffix == '' else 1.4, marker=marker, markersize=4.5, markevery=5,
                        markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, zorder=3 if suffix == '' else 2)
            ax.set_xlim(0.30, 0.95)
            ax.set_ylim(-0.04, 0.15)
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(('Design A' if design == 'designa' else 'and + floor') + '\ndifference from design A, current scores')
            if row == 1:
                ax.set_xlabel('Abstention on quiet question-days (at least)')
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Each frontier minus design A on the current scores (dashed zero line): same data as frontiers_by_score.png, magnified\n'
                 'Top row: design A with other scores. Bottom row: and + floor with each set of scores. 6 tuning topics, official qrels.', fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    diff_out = args.out.with_name(args.out.stem + '_difference.png')
    fig.savefig(diff_out, dpi=160, facecolor=SURFACE)
    print(f'wrote {diff_out}')

    table = args.out.with_suffix('.csv')
    with open(table, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['design', 'scores', 'measure'] + [f'{l:.2f}' for l in LEVELS])
        for (design, suffix), c in curves.items():
            label = next(v[1] for v in VARIANTS if v[0] == suffix)
            for measure, name in MEASURES:
                writer.writerow([design, label, name] + ['' if v is None else f'{v:.4f}' for v in c[measure]])
    print(f'wrote {args.out} and {table}: {len(curves)} sweeps')


if __name__ == '__main__':
    main()
