#!/usr/bin/env python3
"""Figures of the source arbiter's report: the hosted AMCL's own quality against its true error
(online runs), and the online RMS per scenario of the arbiter, TchLocalizer and HybridLocalizer.
Light and dark PNGs.

usage: arb_report_figs.py <arbiter online dir> <tch online dir> <out dir> <tag>
  (arbiter runs named <mode>_<tag>_<case>, e.g. arb_f_b01_full)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tch_report_figs import THEMES, style  # noqa: E402

CASES = ['p00_full', 'p00_indoor', 'b01_full', 'b01_indoor', 'pk_full', 'pk_indoor', 'corridor_f9p',
         'corridor_urjc', 'corridor_gq7', 'campus_f9p', 'campus_urjc', 'campus_gq7']
LABELS = ['URJC\ncompleto', 'URJC\ninterior', 'b01\ncompleto', 'b01\ninterior', 'pk\ncompleto',
          'pk\ninterior', 'pasillo\nF9P', 'pasillo\nURJC', 'pasillo\nGQ7', 'campus\nF9P', 'campus\nURJC',
          'campus\nGQ7']


def fig_quality(A, out, tag):
    good, bad = [], []
    for c in CASES:
        run = f'arb_{tag}_{c}'
        if not (A / f'{run}_status.npy').exists():
            continue
        D = np.load(A / f'{run}.npz')
        gt, am = D['gt'], D['amcl']
        st = np.load(A / f'{run}_status.npy')
        t = st[:, 0]
        m = (t > gt[0, 0]) & (t < gt[-1, 0]) & (t > am[0, 0]) & (t < am[-1, 0]) & np.isfinite(st[:, 22])
        ea = np.hypot(np.interp(t[m], am[:, 0], am[:, 1]) - np.interp(t[m], gt[:, 0], gt[:, 1]),
                      np.interp(t[m], am[:, 0], am[:, 2]) - np.interp(t[m], gt[:, 0], gt[:, 2]))
        q = st[m, 22]
        good.append(q[ea < 0.5])
        bad.append(q[ea > 2.0])
    good, bad = np.concatenate(good), np.concatenate(bad)
    bins = np.linspace(0, 1, 41)
    for tn, th in THEMES.items():
        fig, ax = plt.subplots(figsize=(11, 3.6), facecolor=th['bg'])
        style(ax, th)
        ax.hist(good, bins, density=True, color=th['s'][0], alpha=0.8, label=f'AMCL bien (error < 0,5 m), {len(good)} muestras')
        ax.hist(bad, bins, density=True, color=th['s'][1], alpha=0.7, label=f'AMCL perdido (error > 2 m), {len(bad)} muestras')
        for x, lab in ((0.3, 'quality_min'), (0.6, 'quality_good')):
            ax.axvline(x, color=th['fg2'], ls='--', lw=1.2)
            ax.text(x + 0.01, ax.get_ylim()[1] * 0.9, lab, color=th['fg2'], fontsize=9)
        ax.set_xlabel('calidad que publica AMCL (fracción del scan sobre el mapa en sus mejores partículas)')
        ax.set_ylabel('densidad')
        leg = ax.legend(loc='upper left', frameon=False, fontsize=9)
        for x in leg.get_texts():
            x.set_color(th['fg'])
        fig.tight_layout()
        fig.savefig(out / f'arb_quality_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)
    return float(np.mean(good < 0.3)), float(np.mean(bad < 0.3))


def fig_results(A, Tdir, out, tag):
    E = json.load(open(A / 'eval_final.json'))
    Tt = json.load(open(Tdir / 'eval.json'))
    rows = []
    for c in CASES:
        a = E.get(f'arb_{tag}_{c}', {}).get('tch', {}).get('all', {}).get('rms', np.nan)
        t = Tt.get(f'tch_{c}', {}).get('tch', {}).get('all', {}).get('rms', np.nan)
        h = Tt.get(f'hybrid_{c}', {}).get('tch', {}).get('all', {}).get('rms', np.nan)
        rows.append((a, t, h))
    R = np.array(rows)
    for tn, th in THEMES.items():
        fig, ax = plt.subplots(figsize=(11, 4.0), facecolor=th['bg'])
        style(ax, th)
        x = np.arange(len(CASES))
        for j, (lab, col) in enumerate((('Árbitro', th['s'][0]), ('TchLocalizer', th['s'][2]),
                                        ('HybridLocalizer', th['s'][1]))):
            ax.bar(x + (j - 1) * 0.27, R[:, j], width=0.27, color=col, label=lab, edgecolor=th['bg'])
        ax.set_yscale('log')
        ax.set_ylim(0.05, 3)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=8.5)
        ax.set_ylabel('error RMS (m)')
        leg = ax.legend(loc='upper right', ncol=3, frameon=False, fontsize=9)
        for t_ in leg.get_texts():
            t_.set_color(th['fg'])
        fig.tight_layout()
        fig.savefig(out / f'arb_results_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)
    return R


if __name__ == '__main__':
    A, Tdir, out, tag = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    print('quality < 0.3: AMCL good %.3f, AMCL lost %.3f' % fig_quality(A, out, tag))
    print(fig_results(A, Tdir, out, tag).round(2))
