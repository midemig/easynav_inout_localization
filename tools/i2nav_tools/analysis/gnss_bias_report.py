#!/usr/bin/env python3
"""Figures and tables of gnss_bias.py's results (light and dark versions of each figure).

usage: gnss_bias_report.py <gnss_transitions dir> <bias dir> <out dir>
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_transitions_report import THEMES, legend, style  # noqa: E402  (reads argv[1:3] on import)

GT = Path(sys.argv[1])
BD = Path(sys.argv[2])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
J = json.load(open(BD / 'bias.json'))
EP = np.load(BD / 'bias_epochs.npz', allow_pickle=True)
DSC = {'urjc': 0, 'i2nav': 1, 'fp': 2}
DSN = {'urjc': 'URJC', 'i2nav': 'i2Nav (F9P)', 'fp': 'FusionPortable (GQ7)'}
ORDER = sorted(J['per'], key=lambda k: (DSC[J['per'][k]['ds']], k))
SHORT = {k: J['per'][k]['name'].replace('FusionPortable ', 'FP ').replace('i2Nav ', '')
         for k in ORDER}
wrap = lambda a: (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi  # noqa: E731


def save(fig, name, T, theme):
    fig.patch.set_facecolor(T['bg'])
    fig.savefig(OUT / f'{name}_{theme}.png', dpi=130, facecolor=T['bg'], bbox_inches='tight')
    plt.close(fig)


def decomposition():
    out = {}
    e, seq, t, ctx = EP['e'], EP['seq'], EP['t'], EP['ctx']
    for k in ORDER:
        m = seq == k
        ee, tt = e[m], t[m]
        mu = ee.mean(0)
        tot = np.mean(np.sum(ee ** 2, 1))
        wm = np.array([ee[np.abs(tt - x) < 15].mean(0) for x in tt])
        out[k] = dict(mean=float(mu @ mu / tot), slow=float(np.mean(np.sum((wm - mu) ** 2, 1)) / tot),
                      fast=float(np.mean(np.sum((ee - wm) ** 2, 1)) / tot), rms=float(math.sqrt(tot)))
        o = m & (ctx != 'covered')
        eo, to = e[o], t[o]
        wo = np.array([eo[np.abs(to - x) < 15].mean(0) for x in to])
        out[k].update(sigma_b=float(math.sqrt(np.mean(np.sum(wo ** 2, 1)) / 2)),
                      sigma_w=float(math.sqrt(np.mean(np.sum((eo - wo) ** 2, 1)) / 2)),
                      sigma_rep=float(np.median(np.sqrt((EP['sig'][o] ** 2).mean(1)))))
    return out


DEC = decomposition()


def fig_example(T, theme):
    keys = ['i2nav_street02', 'i2nav_building01']
    fig, axs = plt.subplots(len(keys), 1, figsize=(10, 2.6 * len(keys)), squeeze=False)
    for ax, k in zip(axs[:, 0], keys):
        style(ax, T)
        a = np.load(GT / f'{k}.npz', allow_pickle=True)
        t, v, e = a['t'], a['valid'], a['err']
        R = yaml.safe_load(open(GT / f'{k}.yaml'))
        for s0, s1 in R['stretches']:
            ax.axvspan(s0, s1, color=T['shade'], lw=0)
        for c, lab, col in ((0, 'error Este', T['s'][0]), (1, 'error Norte', T['s'][1])):
            ax.plot(t[v], e[v, c], '.', ms=2.5, color=col, alpha=0.5)
            tv = t[v]
            wm = np.array([e[v][np.abs(tv - x) < 15, c].mean() for x in tv])
            gap = np.nonzero(np.diff(tv) > 3)[0] + 1
            ax.plot(np.insert(tv, gap, np.nan), np.insert(wm, gap, np.nan), '-', lw=1.8, color=col,
                    label=lab + ' · media 30 s')
        ax.axhline(0, color=T['fg2'], lw=0.8)
        ax.set_ylabel('m', fontsize=8)
        ax.set_title(R['name'], fontsize=9, loc='left')
        ax.set_xlim(0, R['duration'])
    axs[-1, 0].set_xlabel('s (sombreado: bajo techo)', fontsize=8)
    legend(axs[0, 0], T, loc='upper right', ncol=2)
    fig.tight_layout()
    save(fig, 'bias_example', T, theme)


def fig_decomp(T, theme):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    style(ax, T)
    y = np.arange(len(ORDER))
    left = np.zeros(len(ORDER))
    for key, lab, col in (('mean', 'sesgo constante de la secuencia', T['s'][0]),
                          ('slow', 'sesgo lento (medias de 30 s)', T['s'][1]),
                          ('fast', 'ruido rápido (< 30 s)', T['s'][2])):
        w = np.array([DEC[k][key] for k in ORDER])
        ax.barh(y, w, left=left, color=col, height=0.62, label=lab, edgecolor=T['bg'], lw=1.5)
        left += w
    ax.set_yticks(y)
    ax.set_yticklabels([f"{SHORT[k]}  ·  τ {J['per'][k]['tau_c']:.0f} s" for k in ORDER], fontsize=8,
                       color=T['fg2'])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('fracción del error cuadrático medio', fontsize=8)
    legend(ax, T, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    save(fig, 'bias_decomp', T, theme)


def fig_acf(T, theme):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    style(ax, T)
    for k in ORDER:
        r = np.array(J['per'][k]['acf'], float)
        ax.plot(np.arange(len(r)), r, color=T['s'][DSC[J['per'][k]['ds']]], lw=1.4, alpha=0.85)
    ax.axhline(1 / math.e, color=T['fg2'], lw=1, ls='--')
    ax.text(58, 1 / math.e + 0.03, '1/e', color=T['fg2'], fontsize=8, ha='right')
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=T['s'][i], lw=2, label=DSN[d]) for d, i in DSC.items()]
    lg = ax.legend(handles=hs, frameon=False, fontsize=8)
    for t in lg.get_texts():
        t.set_color(T['fg2'])
    ax.set_xlabel('desfase (s)', fontsize=8)
    ax.set_ylabel('autocorrelación del error', fontsize=8)
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.3, 1.02)
    fig.tight_layout()
    save(fig, 'bias_acf', T, theme)


def angles():
    e, seq = EP['e'], EP['seq']
    name2key = {J['per'][k]['name']: k for k in J['per']}
    aB, aW, proj = [], [], []
    for w in J['windows']['30']:
        if w['consist'] < 0.8:
            continue
        m = np.array([w['mx'], w['my']]) - e[seq == name2key[w['seq']]].mean(0)
        if np.hypot(*m) < 0.7:
            continue
        B = np.array([w['Bx'], w['By']])
        if np.hypot(*B) > 0.04:
            aB.append(math.atan2(m[1], m[0]) - math.atan2(-B[1], -B[0]))
        if np.isfinite(w['wnx']):
            aW.append(math.atan2(m[1], m[0]) - math.atan2(w['wny'], w['wnx']))
            proj.append(m @ np.array([w['wnx'], w['wny']]))
    return wrap(aB), wrap(aW), np.array(proj)


def fig_angles(T, theme):
    aB, aW, proj = angles()
    fig = plt.figure(figsize=(9, 3.6))
    fig.patch.set_facecolor(T['bg'])
    for i, (a, title) in enumerate(((aB, 'respecto a «alejarse del cielo tapado»'),
                                    (aW, 'respecto a «alejarse de la pared»'))):
        ax = fig.add_subplot(1, 2, i + 1, projection='polar')
        ax.set_facecolor(T['bg'])
        bins = np.linspace(-np.pi, np.pi, 17)
        h, _ = np.histogram(a, bins)
        ax.bar((bins[:-1] + bins[1:]) / 2, h / max(len(a), 1), width=2 * np.pi / 16 * 0.92,
               color=T['s'][i], alpha=0.85, edgecolor=T['bg'])
        ax.set_theta_zero_location('E')
        ax.tick_params(colors=T['fg2'], labelsize=7)
        ax.grid(color=T['grid'])
        ax.spines['polar'].set_color(T['grid'])
        ax.set_yticklabels([])
        ax.set_title(f'{title}\nn = {len(a)} ventanas de 30 s', fontsize=9, color=T['fg'], pad=12)
        C, S = np.mean(np.cos(a)), np.mean(np.sin(a))
        ax.annotate('', xy=(math.atan2(S, C), math.hypot(C, S) * ax.get_rmax()), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color=T['fg'], lw=1.6))
    fig.tight_layout()
    save(fig, 'bias_angles', T, theme)
    return dict(nB=len(aB), cosB=float(np.mean(np.cos(aB))), nW=len(aW),
                cosW=float(np.mean(np.cos(aW))), RW=float(np.hypot(np.mean(np.cos(aW)), np.mean(np.sin(aW)))),
                angW=float(np.degrees(math.atan2(np.mean(np.sin(aW)), np.mean(np.cos(aW))))),
                projW=float(np.median(proj)), awayW=float(np.mean(proj > 0)))


def fig_horizon(T, theme):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    style(ax, T)
    hs = [0, 5, 10, 30, 60, 120]
    for k in ORDER:
        c = J['per'][k]['comp_sim']
        r = [c[f'30_{h}'][1] / c[f'30_{h}'][0] for h in hs]
        ax.plot(range(len(hs)), r, '-o', ms=3.5, color=T['s'][DSC[J['per'][k]['ds']]], lw=1.4, alpha=0.85)
    ax.axhline(1, color=T['fg2'], lw=1, ls='--')
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([str(h) for h in hs])
    ax.set_xlabel('antigüedad del sesgo aprendido (s)', fontsize=8)
    ax.set_ylabel('RMS compensado / RMS sin compensar', fontsize=8)
    from matplotlib.lines import Line2D
    lg = ax.legend(handles=[Line2D([], [], color=T['s'][i], lw=2, label=DSN[d]) for d, i in DSC.items()],
                   frameon=False, fontsize=8, loc='upper left')
    for t in lg.get_texts():
        t.set_color(T['fg2'])
    fig.tight_layout()
    save(fig, 'bias_horizon', T, theme)


def fig_odo(T, theme):
    keys = [k for k in ORDER if 'odo_db' in J['per'][k]]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, ds in zip(axs, ('urjc', 'i2nav')):
        style(ax, T)
        A, B = [], []
        for k in keys:
            if J['per'][k]['ds'] != ds:
                continue
            A.append(np.array(J['per'][k]['odo_db']['est']))
            B.append(np.array(J['per'][k]['odo_db']['true']))
        A, B = np.concatenate(A), np.concatenate(B)
        for c, col in ((0, T['s'][0]), (1, T['s'][1])):
            ax.plot(B[:, c], A[:, c], 'o', ms=2, alpha=0.35, mew=0, color=col,
                    label=('Este' if c == 0 else 'Norte'))
        lim = np.percentile(np.abs(B), 99.5) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color=T['fg2'], lw=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_xlabel('cambio real del sesgo en 10 s (m)', fontsize=8)
        ax.set_title(DSN[ds], fontsize=9, loc='left')
    axs[0].set_ylabel('Δfix − Δodometría en 10 s (m)', fontsize=8)
    legend(axs[0], T, loc='upper left', markerscale=3)
    fig.tight_layout()
    save(fig, 'bias_odo', T, theme)


if __name__ == '__main__':
    for theme, T in THEMES.items():
        plt.rcParams['axes.titlecolor'] = T['fg']
        fig_example(T, theme)
        fig_decomp(T, theme)
        fig_acf(T, theme)
        ang = fig_angles(T, theme)
        fig_horizon(T, theme)
        fig_odo(T, theme)
    json.dump(dict(dec=DEC, angles=ang), open(OUT / 'bias_stats.json', 'w'), indent=1)
    print(json.dumps(ang, indent=1))
