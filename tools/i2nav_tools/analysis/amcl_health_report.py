#!/usr/bin/env python3
"""Figures of amcl_health.py: an example run (true AMCL error and the indicators) and the
indicators' AUC per run and context.

usage: amcl_health_report.py <gnss_transitions dir> <health dir> <out dir>
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

GTD, HD, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.argv = [sys.argv[0], GTD, str(OUT)]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_transitions_report import THEMES, style  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
d = np.load(HD / 'amcl_health_series.npz')
IND = [('sigma_part', 'σ partículas'), ('odo_res', 'odometría'), ('gnss_d', 'distancia GNSS'),
       ('score', 'scan–mapa'), ('slide', 'deslizamiento'), ('gnss_nis', 'χ² GNSS del filtro')]
RUNS = [('health_p00_indoor', 'URJC p00'), ('health_b01_indoor', 'building01'),
        ('health_pk_indoor', 'parking00')]


def auc(s, y):
    m = np.isfinite(s)
    s, y = s[m], y[m]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def save(fig, name, T, theme):
    fig.patch.set_facecolor(T['bg'])
    fig.savefig(OUT / f'{name}_{theme}.png', dpi=130, facecolor=T['bg'], bbox_inches='tight')
    plt.close(fig)


for theme, T in THEMES.items():
    plt.rcParams['axes.titlecolor'] = T['fg']
    r = 'health_b01_indoor'
    t, e, cov = d[r + '__t'], d[r + '__err'], d[r + '__covered']
    h = e < 0.5
    fig, axs = plt.subplots(4, 1, figsize=(10, 7.4), sharex=True)
    rows = [('err', 'error real de AMCL (m)', None), ('sigma_part', 'σ partículas (m)', 'sigma_part'),
            ('odo_res', 'AMCL − odometría en 4 s (m)', 'odo_res'),
            ('gnss_d', '|AMCL − GNSS| / σ', 'gnss_d')]
    for ax, (k, lab, thk) in zip(axs, rows):
        style(ax, T)
        y = d[r + '__' + k]
        for a, b in zip(np.nonzero(np.diff(np.r_[0, cov.astype(int)]) == 1)[0],
                        np.nonzero(np.diff(np.r_[cov.astype(int), 0]) == -1)[0]):
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=T['shade'], lw=0)
        bad = e > 1
        ax.plot(t, y, '-', lw=1.1, color=T['s'][0])
        ax.plot(np.where(bad, t, np.nan), np.where(bad, y, np.nan), '-', lw=1.3, color=T['warn'])
        ax.set_yscale('log')
        if thk:
            thr = np.nanpercentile(y[h], 95)
            ax.axhline(thr, color=T['fg2'], lw=1, ls='--')
        ax.set_ylabel(lab, fontsize=8)
    axs[0].axhline(1, color=T['fg2'], lw=1, ls='--')
    axs[-1].set_xlabel('s · rojo: AMCL con más de 1 m de error · discontinua: umbral (p95 sano) · sombreado: bajo techo', fontsize=8)
    axs[0].set_title('i2Nav building01 con mapa 3D solo de interior, sin re-sembrar AMCL', fontsize=9, loc='left')
    fig.tight_layout()
    save(fig, 'health_series', T, theme)

    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.set_facecolor(T['bg'])
    cols = []
    M = []
    for run, rl in RUNS:
        e = d[run + '__err']
        cv = d[run + '__covered']
        for ctxn, m in (('fuera', ~cv), ('bajo techo', cv), ('error < 5 m', e < 5)):
            cols.append(f'{rl}\n{ctxn}')
            M.append([auc((-d[run + '__' + k] if k == 'score' else d[run + '__' + k])[m], (e > 1)[m])
                      for k, _ in IND])
    M = np.array(M).T
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('a', [T['s'][1], T['bg'], T['s'][0]])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                strong = abs(M[i, j] - 0.5) > 0.3
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                        color='#ffffff' if strong else T['fg'])
    ax.set_yticks(range(len(IND)))
    ax.set_yticklabels([l for _, l in IND], fontsize=8, color=T['fg2'])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=7, color=T['fg2'])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, 'health_auc', T, theme)
