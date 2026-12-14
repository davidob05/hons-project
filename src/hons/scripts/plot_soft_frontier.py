import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from hons.scripts.frontier_significance import frontier, load, matrices

MEASURES = [('rr', 'RR′'), ('ap', 'AP′'), ('ndcg', 'NDCG′'), ('rbp', 'RBP′')]
SETS = [
    ('A', 'designa', 'mix:lq', 'Design A (current scores)', '#9c9c9c', None, '--'),
    ('AF_jd_t10k', 'andfloor_jd_t10k', 'and:lq', 'Previous best: hard and + floor, whole-document JEV + monoT5-10k', '#257de0', 'o', '-'),
    ('soft', 'andfloor_jd_t10k_soft', 'soft:lq', 'Soft and + floor, whole-document JEV + monoT5-10k', '#f47230', 's', '-'),
    ('soft_mqv', 'soft_jd_t10k_mqv', 'soft:lq', 'Soft and + floor, whole-document JEV + monoT5-10k + multi-question verifier', '#00b894', '^', '-'),
]
SURFACE, INK, MUTED, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'


def main() -> None:
    p = argparse.ArgumentParser(description='Plot the soft and gate\'s frontier against design A and the previous best, with each minus design A and a 95% bootstrap band over topics')
    p.add_argument('--results', type=Path, default=Path('docs/tuning_results'))
    p.add_argument('--out', type=Path, default=Path('docs/figures/soft_and_frontier.png'))
    p.add_argument('--boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=20261213)
    a = p.parse_args()

    levels = np.round(np.arange(0.30, 0.97 + 1e-9, 0.01), 2)
    data = {k: load(a.results / f'gate_sweep_{f}_full_topics_official.jsonl', sig) for k, f, sig, *_ in SETS}
    topics = sorted({t for v in data['A'].values() for t in v})
    n = len(topics)
    rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(a.boot)]).astype(float)
    one = np.ones((1, n))
    curves, boots = {}, {}
    for k, *_ in SETS:
        keys = sorted(data[k], key=str)
        for m, _ in MEASURES:
            mt = matrices(data[k], keys, topics, m)
            curves[(k, m)] = frontier(mt, one, levels)[:, 0]
            boots[(k, m)] = frontier(mt, W, levels)

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'text.color': INK, 'axes.titlesize': 10, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), sharex=True, facecolor=SURFACE)
    for col, (m, name) in enumerate(MEASURES):
        for row in (0, 1):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        top = axes[0][col]
        for k, _, _, label, color, marker, style in SETS:
            top.plot(levels, curves[(k, m)], color=color, linestyle=style, linewidth=2 if k != 'A' else 1.6, marker=marker, markersize=4.5, markevery=5,
                     markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, zorder=3 if k.startswith('soft') else 2)
        top.set_xlim(0.30, 0.97)
        top.set_title(name)
        top.set_ylabel(f'{name} (best at this abstention or above)')
        bottom = axes[1][col]
        bottom.axhline(0, color='#9c9c9c', linestyle='--', linewidth=1.6)
        for k, _, _, label, color, marker, style in SETS[1:]:
            d = curves[(k, m)] - curves[('A', m)]
            bd = boots[(k, m)] - boots[('A', m)]
            lo, hi = np.nanpercentile(bd, 2.5, axis=1), np.nanpercentile(bd, 97.5, axis=1)
            bottom.fill_between(levels, lo, hi, color=color, alpha=0.13, linewidth=0)
            bottom.plot(levels, d, color=color, linewidth=2, marker=marker, markersize=4.5, markevery=5, markeredgecolor=SURFACE, markeredgewidth=0.8,
                        zorder=3 if k.startswith('soft') else 2)
        bottom.set_xlim(0.30, 0.95)
        bottom.set_ylim(-0.04, 0.19)
        bottom.set_xlabel('Abstention on quiet question-days (at least)')
        bottom.set_ylabel(f'{name} minus design A')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle('Soft and, with and without the multi-question verifier, against the previous best and design A: frontier (best setting at each abstention level or above), 6 tuning topics, official qrels\n'
                 'Bottom row: each minus design A, shaded with the 95% paired bootstrap interval over topics', fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, facecolor=SURFACE)

    table = a.out.with_suffix('.csv')
    with open(table, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['approach', 'measure'] + [f'{l:.2f}' for l in levels])
        for k, _, _, label, *_ in SETS:
            for m, name in MEASURES:
                w.writerow([label, name] + ['' if np.isnan(v) else f'{v:.4f}' for v in curves[(k, m)]])
    print(f'wrote {a.out} and {table}')


if __name__ == '__main__':
    main()
