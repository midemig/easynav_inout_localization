#!/usr/bin/env python3
"""Figures of gnss_bias_components.py: error without AMCL per predictor and sequence, and against
the time since AMCL was lost (i2Nav pooled).

usage: gnss_bias_components_report.py <gnss_transitions dir> <components dir> <out dir>
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GTD, CD, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.argv = [sys.argv[0], GTD, str(OUT)]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_transitions_report import THEMES, legend, style  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
J = json.load(open(CD / 'components.json'))
SHOW = [('crudo', 'GNSS sin corregir'), ('constante', 'restar la constante'),
        ('decae', 'último sesgo → constante'), ('combinado', 'odometría → constante')]
SEGS = ('0-30', '30-60', '60-120', '120-180')


def save(fig, name, T, theme):
    fig.patch.set_facecolor(T['bg'])
    fig.savefig(OUT / f'{name}_{theme}.png', dpi=130, facecolor=T['bg'], bbox_inches='tight')
    plt.close(fig)


def pooled(ds, L='180'):
    out = {}
    for p in [s for s, _ in SHOW] + ['odometria', 'mapa', 'congelado']:
        num = den = 0
        seg = {s: [0.0, 0] for s in SEGS}
        for r in J.values():
            if r['ds'] != ds:
                continue
            b = r['blocks'][L][p]
            if b['n'] and math.isfinite(b['mse']):
                num += b['mse'] * b['n']
                den += b['n']
        out[p] = math.sqrt(num / den) if den else float('nan')
    return out


def pooled_t(ds, L='180'):
    """RMS per segment of time since AMCL was lost, weighting sequences equally."""
    out = {}
    for p in [s for s, _ in SHOW] + ['odometria']:
        out[p] = [math.sqrt(np.mean([r['blocks'][L][p]['by_t'][s] for r in J.values()
                                     if r['ds'] == ds and s in r['blocks'][L][p]['by_t']]))
                  for s in SEGS]
    return out


stats = {ds: dict(p60=pooled(ds, '60'), p180=pooled(ds, '180'), t=pooled_t(ds)) for ds in ('i2nav', 'urjc', 'fp')}
json.dump(stats, open(OUT / 'components_stats.json', 'w'), indent=1)

keys = sorted(J, key=lambda k: ({'urjc': 0, 'i2nav': 1, 'fp': 2}[J[k]['ds']], k))
for theme, T in THEMES.items():
    plt.rcParams['axes.titlecolor'] = T['fg']
    fig, ax = plt.subplots(figsize=(10, 4.2))
    style(ax, T)
    x = np.arange(len(keys))
    wbar = 0.2
    for i, (p, lab) in enumerate(SHOW):
        y = [math.sqrt(J[k]['blocks']['180'][p]['mse']) if J[k]['blocks']['180'][p]['n'] else np.nan for k in keys]
        ax.bar(x + (i - 1.5) * wbar, y, wbar * 0.92, color=T['s'][i], label=lab, edgecolor=T['bg'], lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([J[k]['name'].replace('i2Nav ', '').replace('FusionPortable ', 'FP ')
                        + ('*' if J[k]['amcl'] == 'real' else '') for k in keys],
                       rotation=30, ha='right', fontsize=8, color=T['fg2'])
    ax.set_ylabel('RMS en 180 s sin AMCL (m)', fontsize=8)
    ax.set_yscale('log')
    ax.set_ylim(0.3, 60)
    legend(ax, T, loc='upper left', ncol=2)
    fig.tight_layout()
    save(fig, 'comp_blocks', T, theme)

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    style(ax, T)
    tt = stats['i2nav']['t']
    xs = [15, 45, 90, 150]
    for i, (p, lab) in enumerate(SHOW):
        ax.plot(xs, tt[p], '-o', color=T['s'][i], lw=2, ms=4, label=lab)
    ax.plot(xs, tt['odometria'], '--', color=T['fg2'], lw=1.5, label='solo odometría')
    ax.set_xticks(xs)
    ax.set_xticklabels(['0–30', '30–60', '60–120', '120–180'])
    ax.set_xlabel('s desde que se pierde AMCL', fontsize=8)
    ax.set_ylabel('RMS (m), media de 8 secuencias i2Nav', fontsize=8)
    ax.set_ylim(0, None)
    legend(ax, T, loc='upper left', fontsize=7) if False else legend(ax, T, loc='upper left')
    fig.tight_layout()
    save(fig, 'comp_time', T, theme)
print(json.dumps({ds: {k: {a: round(b, 2) for a, b in v.items()} for k, v in s.items() if k != 't'} for ds, s in stats.items()}, indent=1))
print(json.dumps({k: [round(x, 2) for x in v] for k, v in stats['i2nav']['t'].items()}))
