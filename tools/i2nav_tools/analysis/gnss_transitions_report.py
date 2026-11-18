#!/usr/bin/env python3
"""Figures and statistics of gnss_transitions.py's results (light and dark versions of each
figure, for the HTML report).

usage: gnss_transitions_report.py <dir with <dataset>_<seq>.npz/.yaml> <out dir>
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
LONG = 30.0          # s under cover: an indoor stretch (shorter: a covered passage)
NEES99 = 9.21

THEMES = {
    'light': dict(bg='#fbfbf9', fg='#1d1f22', fg2='#55585e', grid='#e3e3de', shade='#e9e6f5',
                  s=['#2a78d6', '#eb6834', '#1baf7a', '#6250d6'], warn='#e34948', ok='#008300'),
    'dark': dict(bg='#17181b', fg='#ecebe7', fg2='#b9b8b0', grid='#33353a', shade='#2c2843',
                 s=['#3987e5', '#d95926', '#199e70', '#9085e9'], warn='#e66767', ok='#2ea043'),
}
DS = {'urjc': 'URJC (2 recorridos)', 'i2nav': 'i2Nav-Robot (F9P)', 'fp': 'FusionPortable (GQ7)'}
CTX = ['open', 'pre-entry', 'covered', 'post-exit']
CTX_ES = {'open': 'exterior', 'pre-entry': '30 s antes de entrar', 'covered': 'cubierto',
          'post-exit': '60 s tras salir'}

seqs = []
for y in sorted(D.glob('*.yaml')):
    R = yaml.safe_load(open(y))
    A = dict(np.load(y.with_suffix('.npz'), allow_pickle=True))
    R['key'] = y.stem
    seqs.append((R, A))
order = {'urjc': 0, 'i2nav': 1, 'fp': 2, 'sim': 3}
seqs.sort(key=lambda s: (order[s[0]['dataset']], s[0]['name']))


def style(ax, T):
    ax.set_facecolor(T['bg'])
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(T['grid'])
    ax.tick_params(colors=T['fg2'], labelsize=8)
    ax.grid(True, color=T['grid'], lw=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(T['fg2'])
    ax.yaxis.label.set_color(T['fg2'])
    ax.title.set_color(T['fg'])


def save(fig, name, T, theme):
    fig.patch.set_facecolor(T['bg'])
    fig.savefig(OUT / f'{name}_{theme}.png', dpi=130, facecolor=T['bg'], bbox_inches='tight')
    plt.close(fig)


def legend(ax, T, **kw):
    lg = ax.legend(frameon=False, fontsize=8, **kw)
    for t in lg.get_texts():
        t.set_color(T['fg2'])


# ------------------------------------------------------------------ 1. timelines
def fig_timelines(T, theme):
    sel = [s for s in seqs if any(b - a >= LONG for a, b in s[0]['stretches'])]
    fig, axs = plt.subplots(len(sel), 1, figsize=(10, 1.9 * len(sel)), squeeze=False)
    for ax, (R, A) in zip(axs[:, 0], sel):
        style(ax, T)
        for a, b in R['stretches']:
            ax.axvspan(a, b, color=T['shade'], lw=0, zorder=0)
        v = A['valid']
        ax.semilogy(A['t'][v], A['e'][v], '.', ms=3, color=T['s'][0], label='error real |e|')
        tv, sv = A['t'][v], 3 * A['s'][v]
        gap = np.r_[False, np.diff(tv) > 3]
        tv = np.insert(tv, np.nonzero(gap)[0], np.nan)
        sv = np.insert(sv, np.nonzero(gap)[0], np.nan)
        ax.semilogy(tv, sv, '-', lw=1.2, color=T['s'][1], label='3σ reportada')
        nf = A['t'][~v]
        ax.plot(nf, np.full(len(nf), 0.06), '|', ms=6, color=T['warn'], label='sin solución')
        ax.set_ylim(0.05, 80)
        ax.set_xlim(0, R['duration'])
        ax.set_title(R['name'], fontsize=9, loc='left')
        ax.set_ylabel('m', fontsize=8)
    axs[-1, 0].set_xlabel('tiempo desde el inicio (s); sombreado: bajo techo según el mapa')
    legend(axs[0, 0], T, loc='upper right', ncol=3)
    fig.tight_layout()
    save(fig, 'timelines', T, theme)


# ------------------------------------------------------------------ 2/3. aligned profiles
def profiles(kind):
    out = {}
    for R, A in seqs:
        for ev in R['events']:
            if ev['kind'] != kind or ev['covered_s'] < LONG:
                continue
            out.setdefault(R['dataset'], []).append((R, ev))
    return out


def fig_profile(kind, T, theme):
    P = profiles(kind)
    tau = np.array(seqs[0][0]['tau'])
    dss = [d for d in ('urjc', 'i2nav', 'fp') if d in P]
    fig, axs = plt.subplots(2, len(dss), figsize=(3.6 * len(dss), 5.2), squeeze=False,
                            gridspec_kw=dict(height_ratios=[3, 1]), sharex=True)
    for j, ds in enumerate(dss):
        ax, ax2 = axs[0, j], axs[1, j]
        style(ax, T)
        style(ax2, T)
        E = np.array([ev['profile']['e'] for _, ev in P[ds]], float)
        S = np.array([ev['profile']['s'] for _, ev in P[ds]], float)
        V = np.array([ev['profile']['valid'] for _, ev in P[ds]], float)
        for M, col, lab in ((E, T['s'][0], 'error real |e|'), (S, T['s'][1], 'σ reportada')):
            with np.errstate(all='ignore'):
                med = np.nanmedian(M, 0)
                q1, q3 = np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0)
            n = np.sum(np.isfinite(M), 0)
            ok = n >= (1 if len(M) == 1 else max(2, len(M) // 3))
            ax.fill_between(tau, np.where(ok, q1, np.nan), np.where(ok, q3, np.nan),
                            color=col, alpha=0.18, lw=0)
            ax.plot(tau, np.where(ok, med, np.nan), color=col, lw=2, label=lab)
        ax.axvline(0, color=T['fg2'], lw=1, ls='--')
        ax.set_yscale('log')
        ax.set_ylim(0.1, 60)
        ax.set_title(f'{DS[ds]}  ·  n = {len(E)}', fontsize=9, loc='left')
        with np.errstate(all='ignore'):
            avail = np.nanmean(V, 0)
        n = np.sum(np.isfinite(V), 0)
        ax2.plot(tau, np.where(n >= min(2, len(V)), avail, np.nan), color=T['s'][2], lw=2)
        ax2.set_ylim(-0.05, 1.05)
        ax2.axvline(0, color=T['fg2'], lw=1, ls='--')
        ax2.set_xlabel('s desde la ' + ('entrada' if kind == 'entry' else 'salida'), fontsize=8)
        if j == 0:
            ax.set_ylabel('m (mediana y rango intercuartil)', fontsize=8)
            ax2.set_ylabel('fracción\ncon solución', fontsize=8)
            legend(ax, T, loc='upper left' if kind == 'entry' else 'upper right')
    axs[0, 0].set_xlim(-60, 120 if kind == 'exit' else 120)
    fig.tight_layout()
    save(fig, f'profile_{kind}', T, theme)


# ------------------------------------------------------------------ 4. event times
ENTRY_T = [('sigma5', 'σ reportada > 5 m'), ('err_thr', 'error > p95 en exterior'),
           ('err5', 'error > 5 m'), ('fix_lost', 'pierde la solución (≥ 3 s)')]
EXIT_T = [('first_fix', 'primer fix (si había corte)'), ('conv5', 'error < 5 m sostenido'),
          ('conv_thr', 'error < p95 exterior sostenido'), ('sigma_conv', 'σ vuelve a su nivel')]


def fig_times(T, theme):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, kind, keys in ((axs[0], 'entry', ENTRY_T), (axs[1], 'exit', EXIT_T)):
        style(ax, T)
        P = profiles(kind)
        for i, (k, lab) in enumerate(keys):
            for j, ds in enumerate(('urjc', 'i2nav', 'fp')):
                vals = [ev[k] for _, ev in P.get(ds, []) if np.isfinite(ev.get(k, np.nan))]
                y = i + (j - 1) * 0.22
                ax.plot(vals, np.full(len(vals), y), 'o', ms=6, mfc=T['s'][j], mec=T['bg'],
                        mew=1, label=DS[ds] if i == 0 else None)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([lab for _, lab in keys], fontsize=8, color=T['fg2'])
        ax.axvline(0, color=T['fg2'], lw=1, ls='--')
        ax.set_xlabel('s desde la ' + ('entrada' if kind == 'entry' else 'salida'), fontsize=8)
        ax.set_title('Al entrar' if kind == 'entry' else 'Al salir', fontsize=9, loc='left')
        ax.invert_yaxis()
    legend(axs[1], T, loc='lower right')
    fig.tight_layout()
    save(fig, 'event_times', T, theme)


# ------------------------------------------------------------------ 5. consistency
def pooled(ds):
    out = {c: dict(e=[], s=[], nees=[]) for c in CTX}
    for R, A in seqs:
        if R['dataset'] != ds:
            continue
        v = A['valid']
        for c in CTX:
            m = v & (A['ctx'] == c)
            out[c]['e'] += list(A['e'][m])
            out[c]['s'] += list(A['s'][m])
            out[c]['nees'] += list(A['nees'][m])
    return {c: {k: np.array(x) for k, x in d.items()} for c, d in out.items()}


def fig_scatter(T, theme):
    dss = [d for d in ('urjc', 'i2nav', 'fp') if any(s[0]['dataset'] == d for s in seqs)]
    fig, axs = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 3.6), squeeze=False)
    cols = {'open': T['s'][0], 'pre-entry': T['s'][3], 'covered': T['s'][1],
            'post-exit': T['s'][2]}
    for ax, ds in zip(axs[0], dss):
        style(ax, T)
        P = pooled(ds)
        for c in ('open', 'pre-entry', 'post-exit', 'covered'):
            if len(P[c]['e']):
                ax.loglog(P[c]['s'], np.maximum(P[c]['e'], 0.01), 'o', ms=2.5, alpha=0.45,
                          color=cols[c], mew=0, label=CTX_ES[c])
        x = np.array([0.05, 100])
        ax.plot(x, x, color=T['fg2'], lw=1)
        ax.plot(x, 3.03 * x, color=T['warn'], lw=1, ls='--')
        ax.text(0.06, 0.06 * 3.03 * 1.6, '|e| = 3σ', color=T['warn'], fontsize=7, rotation=33)
        ax.text(0.25, 0.25 * 0.45, '|e| = σ', color=T['fg2'], fontsize=7, rotation=33)
        ax.set_xlim(0.05, 60)
        ax.set_ylim(0.01, 80)
        ax.set_xlabel('σ reportada (m)', fontsize=8)
        ax.set_title(DS[ds], fontsize=9, loc='left')
    axs[0, 0].set_ylabel('error real |e| (m)', fontsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls='', marker='o', ms=5, color=cols[c], label=CTX_ES[c]) for c in CTX]
    lg = axs[0, -1].legend(handles=hs, frameon=False, fontsize=8, loc='lower right')
    for t in lg.get_texts():
        t.set_color(T['fg2'])
    fig.tight_layout()
    save(fig, 'consistency_scatter', T, theme)


def fig_ratio(T, theme):
    dss = [d for d in ('urjc', 'i2nav', 'fp') if any(s[0]['dataset'] == d for s in seqs)]
    fig, axs = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 3.2), squeeze=False,
                            sharey=True)
    cols = {'open': T['s'][0], 'pre-entry': T['s'][3], 'covered': T['s'][1],
            'post-exit': T['s'][2]}
    r = np.logspace(-2, 1.5, 300)
    for ax, ds in zip(axs[0], dss):
        style(ax, T)
        P = pooled(ds)
        ax.semilogx(r, 1 - np.exp(-r ** 2 / 2), color=T['fg2'], lw=2.5, alpha=0.5,
                    label='consistente (Rayleigh)')
        for c in CTX:
            x = np.sort(P[c]['e'] / P[c]['s'])
            if len(x) >= 10:
                ax.semilogx(x, np.arange(1, len(x) + 1) / len(x), color=cols[c], lw=1.6,
                            label=CTX_ES[c])
        ax.axvline(3.03, color=T['warn'], lw=1, ls='--')
        ax.set_xlim(0.01, 30)
        ax.set_xlabel('|e| / σ reportada', fontsize=8)
        ax.set_title(DS[ds], fontsize=9, loc='left')
    axs[0, 0].set_ylabel('fracción acumulada', fontsize=8)
    legend(axs[0, 0], T, loc='upper left')
    fig.tight_layout()
    save(fig, 'consistency_ratio', T, theme)


# ------------------------------------------------------------------ 6. phase 1 indicator
def fig_phase1(T, theme):
    dss = [d for d in ('urjc', 'i2nav') if any(s[0]['dataset'] == d for s in seqs)]
    fig, axs = plt.subplots(1, len(dss), figsize=(3.8 * len(dss), 3.6), squeeze=False)
    stats = {}
    for ax, ds in zip(axs[0], dss):
        style(ax, T)
        X, Y, Sg, C = [], [], [], []
        for R, A in seqs:
            if R['dataset'] != ds:
                continue
            m = A['valid'] & np.isfinite(A['rms_w'])
            # error in the window: rms of the true errors over the same 20 s
            t, e = A['t'], A['e']
            for i in np.nonzero(m)[0]:
                w = A['valid'] & (t > t[i] - 20) & (t <= t[i])
                X.append(A['rms_w'][i])
                Y.append(np.sqrt(np.mean((e[w] - e[w].mean()) ** 2)))
                Sg.append(A['s'][i])
                C.append(A['ctx'][i] == 'covered')
        X, Y, Sg, C = map(np.array, (X, Y, Sg, C))
        ax.loglog(X[~C], np.maximum(Y[~C], 0.01), 'o', ms=2.5, alpha=0.4, mew=0,
                  color=T['s'][0], label='exterior')
        ax.loglog(X[C], np.maximum(Y[C], 0.01), 'o', ms=2.5, alpha=0.4, mew=0,
                  color=T['s'][1], label='cubierto')
        x = np.array([0.01, 100])
        ax.plot(x, x, color=T['fg2'], lw=1)
        rho_w = spearmanr(X, Y).correlation
        rho_s = spearmanr(Sg, Y).correlation
        stats[ds] = dict(n=int(len(X)), rho_residual=float(rho_w), rho_sigma=float(rho_s))
        ax.set_title(f'{DS[ds]} · ρ = {rho_w:.2f} (σ reportada: {rho_s:.2f})', fontsize=9,
                     loc='left')
        ax.set_xlabel('residuo GNSS vs odometría alineada, 20 s (m)', fontsize=8)
        ax.set_xlim(0.02, 50)
        ax.set_ylim(0.01, 50)
    axs[0, 0].set_ylabel('dispersión real del error, 20 s (m)', fontsize=8)
    legend(axs[0, 0], T, loc='upper left', markerscale=2)
    fig.tight_layout()
    save(fig, 'phase1', T, theme)
    return stats


# ------------------------------------------------------------------ statistics
def nanmed(x):
    x = np.array([v for v in x if v is not None and np.isfinite(v)], float)
    return (float(np.median(x)), float(np.min(x)), float(np.max(x)), int(len(x))) if len(x) \
        else (None, None, None, 0)


def stats():
    S = dict(sequences=[], events={}, consistency={}, episodes=[], short={})
    for R, A in seqs:
        v = A['valid']
        S['sequences'].append(dict(
            key=R['key'], name=R['name'], dataset=R['dataset'], receiver=R['receiver'],
            duration=R['duration'], epochs=R['n_epochs'], valid=R['n_valid'], lag=R['lag'],
            open_med=R['open_med'], open_p95=R['open_p95'], open_sigma=R['open_sigma'],
            covered_long=sum(1 for a, b in R['stretches'] if b - a >= LONG),
            covered_short=sum(1 for a, b in R['stretches'] if b - a < LONG),
            covered_s=sum(b - a for a, b in R['stretches']), gt_note=R['gt_note'],
            episodes=len(R['episodes'])))
        for ep in R['episodes']:
            S['episodes'].append(dict(seq=R['name'], **ep))
    for kind, keys in (('entry', ENTRY_T + [('sigma2x', ''), ('err10', ''), ('peak_err', ''),
                                             ('avail_covered', ''), ('overconf_covered', '')]),
                       ('exit', EXIT_T + [('first5_err', ''), ('first5_nees', ''),
                                          ('max_err_60', ''), ('overconf_60', '')])):
        P = profiles(kind)
        for ds, evs in P.items():
            S['events'].setdefault(kind, {})[ds] = dict(
                n=len(evs), **{k: nanmed([ev.get(k) for _, ev in evs]) for k, _ in keys},
                outage=sum(1 for _, ev in evs if ev.get('outage')),
                lost=sum(1 for _, ev in evs if np.isfinite(ev.get('fix_lost', np.nan))))
            S['events'][kind][ds]['list'] = [
                dict(seq=R['name'], t=ev['t'], covered_s=ev['covered_s'],
                     **{k: ev.get(k) for k, _ in keys}, base_err=ev['base_err'])
                for R, ev in evs]
    # short covered passages
    for R, A in seqs:
        for ev in R['events']:
            if ev['kind'] == 'entry' and ev['covered_s'] < LONG:
                d = S['short'].setdefault(R['dataset'], dict(n=0, peak=[], base=[], lost=0))
                d['n'] += 1
                d['peak'].append(ev['peak_err'])
                d['base'].append(ev['base_err'])
                d['lost'] += int(np.isfinite(ev['fix_lost']))
    for ds, d in S['short'].items():
        d['peak'] = nanmed(d['peak'])
        d['base'] = nanmed(d['base'])
    for ds in ('urjc', 'i2nav', 'fp'):
        if not any(s[0]['dataset'] == ds for s in seqs):
            continue
        P = pooled(ds)
        S['consistency'][ds] = {}
        for c in CTX:
            e, s, n = P[c]['e'], P[c]['s'], P[c]['nees']
            if len(e) < 5:
                continue
            S['consistency'][ds][c] = dict(
                n=int(len(e)), med_e=float(np.median(e)), p95_e=float(np.percentile(e, 95)),
                med_s=float(np.median(s)), med_ratio=float(np.median(e / s)),
                over=float(np.mean(n > NEES99)), under=float(np.mean(e / s < 0.3)),
                # sigma that would make the context consistent: rms per axis
                true_sigma=float(np.sqrt(np.mean(e ** 2) / 2)))
    return S


if __name__ == '__main__':
    for theme, T in THEMES.items():
        plt.rcParams['axes.titlecolor'] = T['fg']
        fig_timelines(T, theme)
        fig_profile('entry', T, theme)
        fig_profile('exit', T, theme)
        fig_times(T, theme)
        fig_scatter(T, theme)
        fig_ratio(T, theme)
        ph = fig_phase1(T, theme)
    S = stats()
    S['phase1'] = ph
    with open(OUT / 'stats.json', 'w') as f:
        json.dump(S, f, indent=1, default=float)
    print(json.dumps({k: S[k] for k in ('consistency', 'short', 'phase1')}, indent=1))
