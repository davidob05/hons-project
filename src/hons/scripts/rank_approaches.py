import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from hons.scripts.frontier_significance import MEASURES, NAMES, frontier, load, matrices

APPROACHES = [
    ('A', 'designa', '', 'mix:lq'),
    ('A_jd', 'designa', '_jd', 'mix:lq'),
    ('A_jq', 'designa', '_jq', 'mix:lq'),
    ('A_jqd', 'designa', '_jqd', 'mix:lq'),
    ('A_t10k', 'designa', '_t10k', 'mix:lq'),
    ('A_jd_t10k', 'designa', '_jd_t10k', 'mix:lq'),
    ('AF', 'andfloor', '', 'and:lq'),
    ('AF_jd', 'andfloor', '_jd', 'and:lq'),
    ('AF_jq', 'andfloor', '_jq', 'and:lq'),
    ('AF_jqd', 'andfloor', '_jqd', 'and:lq'),
    ('AF_t10k', 'andfloor', '_t10k', 'and:lq'),
    ('AF_t10kq', 'andfloor', '_t10kq', 'and:lq'),
    ('AF_jd_t10k', 'andfloor', '_jd_t10k', 'and:lq'),
    ('AF_jqd_t10k', 'andfloor', '_jqd_t10k', 'and:lq'),
]
GROUPS = [
    ('and + floor, whole-document JEV', ['AF_jd', 'AF_jd_t10k', 'AF_jqd', 'AF_jqd_t10k']),
    ('and + floor, windowed JEV', ['AF', 'AF_t10k', 'AF_t10kq', 'AF_jq']),
    ('design A, topic query', ['A', 'A_jd', 'A_t10k', 'A_jd_t10k']),
    ('design A, question-specific query', ['A_jq', 'A_jqd']),
]
RANGES = [('whole', 0.30, 0.95), ('low', 0.30, 0.60), ('mid', 0.60, 0.80), ('strict', 0.80, 0.95)]


def tiers(order: list, obs: np.ndarray, boot: np.ndarray) -> list:
    left = list(order)
    out = []
    while left:
        lead = left[0]
        members = [k for k in left if k == lead or np.percentile(boot[:, lead] - boot[:, k], 2.5) <= 0]
        out.append(members)
        left = [k for k in left if k not in members]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description='Rank the gate-sweep approaches by the mean height of their frontier and group them into tiers that the 6 tuning topics cannot separate')
    p.add_argument('--results', type=Path, default=Path('docs/tuning_results'))
    p.add_argument('--boot', type=int, default=3000)
    p.add_argument('--seed', type=int, default=20261213)
    p.add_argument('--out', type=Path, default=Path('docs/tuning_results/approach_tiers.json'))
    a = p.parse_args()

    found = [(lab, d, s, sig) for lab, d, s, sig in APPROACHES if (a.results / f'gate_sweep_{d}{s}_full_topics_official.jsonl').exists()]
    data = {lab: load(a.results / f'gate_sweep_{d}{s}_full_topics_official.jsonl', sig) for lab, d, s, sig in found}
    labels = [x[0] for x in found]
    keys = sorted(set.intersection(*(set(v) for v in data.values())), key=str)
    topics = sorted({t for v in data[labels[0]].values() for t in v})
    n = len(topics)
    rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(a.boot)]).astype(float)
    one = np.ones((1, n))
    levels = np.round(np.arange(0.30, 0.95 + 1e-9, 0.01), 3)
    print(f'{len(labels)} approaches, {len(keys)} shared settings, {n} topics, {a.boot} bootstrap resamples', flush=True)

    obs = {r[0]: np.zeros((len(labels), len(MEASURES))) for r in RANGES}
    boot = {r[0]: np.zeros((a.boot, len(labels), len(MEASURES))) for r in RANGES}
    for i, lab in enumerate(labels):
        for j, m in enumerate(MEASURES):
            mt = matrices(data[lab], keys, topics, m)
            fo = frontier(mt, one, levels)[:, 0]
            fb = frontier(mt, W, levels)
            for name, lo, hi in RANGES:
                sel = (levels >= lo - 1e-9) & (levels <= hi + 1e-9)
                obs[name][i, j] = np.nanmean(fo[sel])
                boot[name][:, i, j] = np.nanmean(fb[sel], axis=0)
        print(f'  {lab} done', flush=True)

    report = {}
    for name, lo, hi in RANGES:
        o = obs[name].mean(axis=1)
        b = boot[name].mean(axis=2)
        order = list(np.argsort(-o))
        ranks = (-b).argsort(axis=1).argsort(axis=1) + 1
        tt = tiers(order, o, b)
        print(f'\n{name} range, abstention {lo:.2f} to {hi:.2f}: mean frontier height')
        print(f"  {'tier':>4} {'approach':12s} {'mean4':>6} " + ' '.join(f'{NAMES[m]:>6s}' for m in MEASURES) + f" {'gap to tier lead [95%]':>24s} {'rank [95%]':>11s} {'P(best)':>7s}")
        rows = []
        for t, members in enumerate(tt, 1):
            lead = members[0]
            for k in members:
                d = b[:, lead] - b[:, k]
                lo95, hi95 = np.percentile(d, 2.5), np.percentile(d, 97.5)
                rlo, rhi = np.percentile(ranks[:, k], 2.5), np.percentile(ranks[:, k], 97.5)
                pb = float(np.mean(ranks[:, k] == 1))
                print(f'  {t:>4} {labels[k]:12s} {o[k]:6.3f} ' + ' '.join(f'{obs[name][k, j]:6.3f}' for j in range(len(MEASURES))) + f' {o[lead] - o[k]:+.3f} [{lo95:+.3f},{hi95:+.3f}] {int(rlo):>4d}–{int(rhi):<4d}  {pb:6.2f}')
                rows.append({'tier': t, 'approach': labels[k], 'mean4': float(o[k]), **{m: float(obs[name][k, j]) for j, m in enumerate(MEASURES)},
                             'gap_to_lead': float(o[lead] - o[k]), 'gap_ci': [float(lo95), float(hi95)], 'rank_ci': [float(rlo), float(rhi)], 'p_best': pb})
        groups = []
        print(f'  groups, paired bootstrap of the difference of group means [95%], and the share of member pairs the first group wins')
        idx = {lab: i for i, lab in enumerate(labels)}
        for (g1, m1), (g2, m2) in itertools.combinations(GROUPS, 2):
            i1, i2 = [idx[x] for x in m1 if x in idx], [idx[x] for x in m2 if x in idx]
            if not i1 or not i2:
                continue
            d = b[:, i1].mean(axis=1) - b[:, i2].mean(axis=1)
            od = o[i1].mean() - o[i2].mean()
            wins = np.mean([o[x] > o[y] for x in i1 for y in i2])
            per_m = [obs[name][i1, j].mean() - obs[name][i2, j].mean() for j in range(len(MEASURES))]
            print(f'    {g1} minus {g2}: {od:+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]  ' + ' '.join(f'{NAMES[m]} {v:+.3f}' for m, v in zip(MEASURES, per_m)) + f'  wins {wins:.2f}')
            groups.append({'a': g1, 'b': g2, 'diff': float(od), 'ci': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'by_measure': dict(zip(MEASURES, map(float, per_m))), 'wins': float(wins)})
        report[name] = {'range': [lo, hi], 'rows': rows, 'groups': groups}
    a.out.write_text(json.dumps({'topics': topics, 'boot': a.boot, 'seed': a.seed, 'levels_step': 0.01, 'ranges': report}, indent=1))
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
