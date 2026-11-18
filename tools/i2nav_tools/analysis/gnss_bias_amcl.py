#!/usr/bin/env python3
"""GNSS bias compensation with a real AMCL run (recorded with run_experiment.sh): the bias is learnt
as an exponential average of fix - AMCL antenna position while AMCL is usable (outside cover), and
applied h s later. Compared with the simulated AMCL of gnss_bias.py (ground truth + 0.3 m noise).

usage: gnss_bias_amcl.py <gnss_transitions dir> <out dir> <key>:<run> [...]
  e.g. urjc_prueba_00:amcl_gyro i2nav_parking00:amcl_i2nav_parking00
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GTD, OUT = sys.argv[1], Path(sys.argv[2])
pairs = [a.split(':') for a in sys.argv[3:]]
sys.argv = [sys.argv[0], GTD, str(OUT)]          # gnss_bias reads its dirs from argv on import
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnss_bias as GB  # noqa: E402
from gnss_transitions_report import THEMES, legend, style  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
HS = (0, 10, 30, 60)


def ema(t, z, avail, tau):
    est = np.full((len(t), 2), np.nan)
    b, tl = None, None
    for i in range(len(t)):
        if avail[i]:
            b = z[i].copy() if b is None else b + (1 - math.exp(-(t[i] - tl) / tau)) * (z[i] - b)
            tl = t[i]
        if b is not None:
            est[i] = b
    return est


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x ** 2, 1)))) if len(x) else float('nan')


def save(fig, name, T, theme):
    fig.patch.set_facecolor(T['bg'])
    fig.savefig(OUT / f'{name}_{theme}.png', dpi=130, facecolor=T['bg'], bbox_inches='tight')
    plt.close(fig)


res, series = {}, {}
for key, run in pairs:
    R, A, S, E = GB.load(key)
    t, e, v, ctx = A['t'], A['err'], A['valid'], A['ctx']
    tr = GB.amcl_track(E['ds'], E['seq'], S, E, R['lag'], run)
    if tr is None:
        print(f'{key}: no AMCL recording in runs/{run}')
        continue
    axy, aok = tr
    truth = A['fix_xy'] - e
    gt_ant = np.where(np.isfinite(truth), truth, E['ant'])
    aerr = axy - gt_ant
    an = np.hypot(*aerr.T)
    z = A['fix_xy'] - axy                         # measured bias: fix - AMCL antenna
    out = dict(name=R['name'], run=run,
               amcl_med=float(np.nanmedian(an[aok])), amcl_p95=float(np.nanpercentile(an[aok], 95)),
               amcl_med_open=float(np.nanmedian(an[aok & (ctx != 'covered')])),
               amcl_med_cov=float(np.nanmedian(an[aok & (ctx == 'covered')])) if (aok & (ctx == 'covered')).any() else float('nan'),
               amcl_valid=float(aok.mean()))
    for label, avail_extra in (('todo fuera de techo', None), ('AMCL < 1 m (oráculo)', 1.0)):
        avail = v & aok & np.isfinite(z[:, 0]) & (ctx != 'covered')
        if avail_extra:
            avail &= an < avail_extra
        for tau in (10.0, 30.0):
            est = ema(t, z, avail, tau)
            rows = {}
            for h in HS:
                k = np.searchsorted(t, t - h, side='right') - 1 if h else np.arange(len(t))
                bd = np.where((k >= 0)[:, None], est[np.clip(k, 0, len(t) - 1)], np.nan)
                for scope, m0 in (('fuera', v & (ctx != 'covered')), ('bajo techo', v & (ctx == 'covered')),
                                  ('todo', v)):
                    m = m0 & np.isfinite(bd[:, 0])
                    rows[f'{scope}_{h}'] = (rms(e[m]), rms(e[m] - bd[m]), int(m.sum()))
            out[f'{label}|{tau:.0f}'] = rows
            if label == 'todo fuera de techo' and tau == 30.0:
                series[key] = dict(t=t, e=np.where(v, np.hypot(*e.T), np.nan),
                                   ec=np.where(v, np.hypot(*(e - est).T), np.nan),
                                   amcl=np.where(aok, an, np.nan), stretches=R['stretches'],
                                   name=R['name'])
    # the simulated AMCL of gnss_bias.py, same scopes, for comparison
    avail = v & (ctx != 'covered')
    est = GB.ema_bias(t, e, avail, 30.0)[0]
    out['simulado|30'] = {f'{scope}_0': (rms(e[m]), rms(e[m] - est[m]), int(m.sum()))
                          for scope, m in (('fuera', v & (ctx != 'covered') & np.isfinite(est[:, 0])),
                                           ('bajo techo', v & (ctx == 'covered') & np.isfinite(est[:, 0])),
                                           ('todo', v & np.isfinite(est[:, 0])))}
    res[key] = out
    r = out['todo fuera de techo|30']
    print(f"{R['name']}: AMCL error median {out['amcl_med']:.2f} m (p95 {out['amcl_p95']:.2f}; outside cover "
          f"{out['amcl_med_open']:.2f}, under cover {out['amcl_med_cov']:.2f}); GNSS outside cover "
          f"{r['fuera_0'][0]:.2f} -> {r['fuera_0'][1]:.2f} m (h 0), {r['fuera_30'][1]:.2f} (h 30); "
          f"under cover {r['bajo techo_0'][0]:.2f} -> {r['bajo techo_0'][1]:.2f}; simulated outside "
          f"{out['simulado|30']['fuera_0'][1]:.2f}", flush=True)

json.dump(res, open(OUT / 'bias_amcl.json', 'w'), indent=1, default=float)

for theme, T in THEMES.items():
    plt.rcParams['axes.titlecolor'] = T['fg']
    fig, axs = plt.subplots(len(series), 1, figsize=(10, 2.4 * len(series)), squeeze=False)
    for ax, (key, s) in zip(axs[:, 0], series.items()):
        style(ax, T)
        for a, b in s['stretches']:
            ax.axvspan(a, b, color=T['shade'], lw=0)
        ax.semilogy(s['t'], s['e'], '-', lw=1.2, color=T['s'][0], label='GNSS sin compensar')
        ax.semilogy(s['t'], s['ec'], '-', lw=1.2, color=T['s'][2], label='GNSS − sesgo aprendido con AMCL')
        ax.semilogy(s['t'], s['amcl'], '-', lw=1.0, color=T['s'][3], alpha=0.8, label='error de AMCL')
        ax.set_ylim(0.05, 60)
        ax.set_xlim(0, s['t'][-1])
        ax.set_ylabel('m', fontsize=8)
        ax.set_title(s['name'], fontsize=9, loc='left')
    axs[-1, 0].set_xlabel('s (sombreado: bajo techo; el sesgo solo se aprende fuera)', fontsize=8)
    legend(axs[0, 0], T, loc='upper right', ncol=3)
    fig.tight_layout()
    save(fig, 'bias_amcl_series', T, theme)
