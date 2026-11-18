#!/usr/bin/env python3
"""Assessment report of the source arbiter (2026-11-13): fills the HTML template
<report dir>/valoracion_tpl.html with inline SVG charts and tables and writes
<report dir>/valoracion_arbitro.html.

Inputs ($H = /naspool/bagfiles/in_out/hybrid_loc_ws):
  $H/arbiter/tr_arbk.json, tr_arbi.json, tr_arbj.json   arb_transitions.py of the 16 earlier cases
  $H/arbiter/tr_arbn.json                               the 2026-11-13 URJC sequences (arb_n_*:
                                                        code of arb_k; tch_*, hybrid_*)
  $H/arbiter/tr_arbo.json, tr_arbp.json, tr_arbq.json   + ambiguous anchors (o), + scale held for
                                                        biased sources (p, final), + GNSS
                                                        bias_sigma 4 m (q)
  $H/arbiter/online/<run>_pose.csv, <run>.npz           error over time (tch_online.py)
  $H/analysis/gnss_predict/gnss_predict.json, gnss_predict_epochs.npz   (gnss_predict.py)
Template tokens: {{DOT_OLD}}, {{DOT_NEW}}, {{TS}}, {{ROWS_OLD}}, {{ROWS_NEW}}, {{GNSS_ROWS}},
{{EXIT}}, {{COV_ROWS}}, {{PLACE_ROWS}}, {{STAT_*}}.

usage: arb_assessment_report.py [report dir]
"""
import os
import json
import math
import sys
from pathlib import Path

import numpy as np

H = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws'))
ON = H / 'arbiter/online'
REP = Path(sys.argv[1]) if len(sys.argv) > 1 else H / 'arbiter/report'

OLD = [('p00_full', 'URJC p00 · mapa completo'), ('p00_indoor', 'URJC p00 · mapa interior'),
       ('p01_full', 'URJC p01 · mapa completo'), ('p01_indoor', 'URJC p01 · mapa interior'),
       ('p02_full', 'URJC p02 · mapa completo'), ('p02_indoor', 'URJC p02 · mapa interior'),
       ('b01_full', 'i2Nav building01 · completo'), ('b01_indoor', 'i2Nav building01 · interior'),
       ('pk_full', 'i2Nav parking00 · completo'), ('pk_indoor', 'i2Nav parking00 · interior'),
       ('corridor_f9p', 'Sim pasillo · F9P'), ('corridor_urjc', 'Sim pasillo · receptor URJC'),
       ('corridor_gq7', 'Sim pasillo · GQ7'), ('campus_f9p', 'Sim campus · F9P'),
       ('campus_urjc', 'Sim campus · receptor URJC'), ('campus_gq7', 'Sim campus · GQ7')]
NEW = [('gi1_indoor', 'gps_inout_1 · mapa interior'), ('gi1_full', 'gps_inout_1 · mapa completo'),
       ('gi2_indoor', 'gps_inout_2 · mapa interior'), ('gi2_full', 'gps_inout_2 · mapa completo'),
       ('gb1_indoor', 'bridge_1 · mapa interior'), ('gb1_full', 'bridge_1 · mapa completo'),
       ('gc1_indoor', 'canyon · mapa interior'), ('gc1_full', 'canyon · mapa completo')]
# Baselines of the earlier cases (single runs, 2026-11-04/05 for i2Nav and simulation, this session
# for URJC p01/p02)
TCH = dict(p00_full=.30, p00_indoor=.77, p01_full=.36, p01_indoor=4.36, p02_full=1.09, p02_indoor=.64,
           b01_full=.15, b01_indoor=.49, pk_full=.19, pk_indoor=.77, corridor_f9p=.26,
           corridor_urjc=.39, corridor_gq7=.34, campus_f9p=.17, campus_urjc=.17, campus_gq7=.22)
HYB = dict(p00_full=1.10, p00_indoor=.62, p01_full=.39, p01_indoor=1.65, p02_full=1.53,
           p02_indoor=15.68, b01_full=.40, b01_indoor=1.81, pk_full=.14, pk_indoor=1.03,
           corridor_f9p=1.12, campus_f9p=.59)
NOCAP = dict(p00_full=.25, p00_indoor=.34, b01_full=.13, b01_indoor=.74, pk_full=.14, pk_indoor=1.59,
             corridor_f9p=.95, corridor_urjc=.89, corridor_gq7=.57, campus_f9p=.15,
             campus_urjc=.22, campus_gq7=.17)


def f2(v, d=2):
    return '–' if v is None or (isinstance(v, float) and not math.isfinite(v)) else f'{v:.{d}f}'.replace('.', ',')


def dot_plot(cases, vals, label):
    """Dot plot on a log axis: one row per case, hybrid / TCH / arbiter."""
    W, LAB, R = 760, 215, 20
    x0, x1 = LAB, W - R
    lo, hi = math.log10(0.08), math.log10(40)
    X = lambda v: x0 + (math.log10(min(max(v, 0.08), 40)) - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    rowh, top = 26, 14
    Hh = top + rowh * len(cases) + 34
    s = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="{label}" class="chart">']
    for tk in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20):
        s.append(f'<line x1="{X(tk):.1f}" x2="{X(tk):.1f}" y1="{top - 4}" y2="{Hh - 30}" class="grid"/>')
        s.append(f'<text x="{X(tk):.1f}" y="{Hh - 14}" class="tick" text-anchor="middle">{f2(tk, 1).rstrip("0").rstrip(",")}</text>')
    s.append(f'<text x="{x1}" y="{Hh - 1}" class="tick" text-anchor="end">error RMS (m), escala logarítmica</text>')
    for i, (c, name) in enumerate(cases):
        y = top + rowh * i + rowh / 2
        if i and i % 2 == 0:
            s.append(f'<line x1="0" x2="{W}" y1="{y - rowh / 2:.1f}" y2="{y - rowh / 2:.1f}" class="sep"/>')
        s.append(f'<text x="{LAB - 12}" y="{y + 4:.1f}" class="lab" text-anchor="end">{name}</text>')
        v = [(vals[c].get('hyb'), 'c3', 'Híbrido'), (vals[c].get('tch'), 'c2', 'TCH'), (vals[c].get('arb'), 'c1', 'Árbitro')]
        xs = [X(a) for a, _, _ in v if a]
        if xs:
            s.append(f'<line x1="{min(xs):.1f}" x2="{max(xs):.1f}" y1="{y:.1f}" y2="{y:.1f}" class="span"/>')
        for a, cl, nm in v:
            if a:
                s.append(f'<circle cx="{X(a):.1f}" cy="{y:.1f}" r="{6.5 if cl == "c1" else 5.5}" class="{cl} dot">'
                         f'<title>{name} · {nm}: {f2(a)} m</title></circle>')
    s.append('</svg>')
    return '\n'.join(s)


def err_series(run, data):
    D = np.load(ON / f'{run}.npz')
    P = np.loadtxt(ON / f'{run}_pose.csv', delimiter=',', skiprows=1)
    gt = D['gt']
    t = np.arange(max(gt[0, 0], P[0, 0]) + 1, min(gt[-1, 0], P[-1, 0]) - 1, 1.0)
    e = np.hypot(np.interp(t, P[:, 0], P[:, 1]) - np.interp(t, gt[:, 0], gt[:, 1]),
                 np.interp(t, P[:, 0], P[:, 2]) - np.interp(t, gt[:, 0], gt[:, 2]))
    cov = np.interp(t, D['covered'][:, 0], D['covered'][:, 1]) > 0.5
    return t - gt[0, 0], e, cov


def time_series(series, emax, label):
    W2, H2, L2, B2 = 760, 260, 44, 34
    E = {r: err_series(r, None) for r, _, _ in series}
    tmax = max(v[0][-1] for v in E.values())
    TX = lambda t: L2 + t / tmax * (W2 - L2 - 12)  # noqa: E731
    EY = lambda e: H2 - B2 - min(e, emax) / emax * (H2 - B2 - 16)  # noqa: E731
    s = [f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="{label}" class="chart">']
    t, e, cov = E[series[-1][0]]
    edges = np.flatnonzero(np.diff(cov.astype(int)))
    for g in np.split(np.arange(len(t)), edges + 1):
        if cov[g[0]]:
            s.append(f'<rect x="{TX(t[g[0]]):.1f}" y="16" width="{max(TX(t[g[-1]]) - TX(t[g[0]]), 1):.1f}" '
                     f'height="{H2 - B2 - 16}" class="roofband"><title>bajo techo</title></rect>')
    step = 1 if emax <= 4 else 2
    for v in range(0, int(emax) + 1, step):
        s.append(f'<line x1="{L2}" x2="{W2 - 12}" y1="{EY(v):.1f}" y2="{EY(v):.1f}" class="grid"/>')
        s.append(f'<text x="{L2 - 8}" y="{EY(v) + 4:.1f}" class="tick" text-anchor="end">{v}</text>')
    for v in range(0, int(tmax) + 1, 60):
        s.append(f'<text x="{TX(v):.1f}" y="{H2 - B2 + 16}" class="tick" text-anchor="middle">{v}</text>')
    s.append(f'<text x="{W2 - 12}" y="{H2 - 2}" class="tick" text-anchor="end">tiempo (s) · franjas: antena bajo techo</text>')
    s.append(f'<text x="{L2}" y="11" class="tick">error (m)</text>')
    for r, cl, nm in series:
        t, e, _ = E[r]
        pts = ' '.join(f'{TX(a):.1f},{EY(b):.1f}' for a, b in zip(t, e))
        s.append(f'<polyline points="{pts}" class="{cl} line" fill="none"><title>{nm}</title></polyline>')
    s.append('</svg>')
    return '\n'.join(s)


def exit_chart(E):
    """Median |error - session bias| and reported sigma against the time since the antenna left
    the last roof, for the January receiver configuration and the 2026-11-13 one."""
    bins = [(0, 5), (5, 15), (15, 30), (30, 60), (60, 121)]
    names = ['0–5', '5–15', '15–30', '30–60', '60–120']
    groups = [('enero (p00–p03)', ['p00', 'p01', 'p02', 'p03']), ('13-11 (gi1, gi2, gb1, gc1)', ['gi1', 'gi2', 'gb1', 'gc1'])]
    W, Hc, L, B, gap = 760, 250, 44, 40, 40
    pw = (W - L - gap - 12) / 2
    ymax = 9.0
    Y = lambda v: Hc - B - min(v, ymax) / ymax * (Hc - B - 26)  # noqa: E731
    s = [f'<svg viewBox="0 0 {W} {Hc}" role="img" aria-label="Error y sigma tras salir" class="chart">']
    for gi, (gname, ss) in enumerate(groups):
        x0 = L + gi * (pw + gap)
        X = lambda i: x0 + (i + 0.5) * pw / len(bins)  # noqa: E731,B023
        s.append(f'<text x="{x0}" y="12" class="lab">{gname}</text>')
        for v in range(0, int(ymax) + 1, 2):
            s.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>')
            if gi == 0:
                s.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{v}</text>')
        el, sg = [], []
        for a, b in bins:
            e_, g_ = [], []
            for q in ss:
                m = (~E[q + '_roof']) & (E[q + '_since_roof'] >= a) & (E[q + '_since_roof'] < b)
                e_ += list(np.hypot(*E[q + '_e_loc'][m].T)); g_ += list(E[q + '_sig'][m])
            el.append(np.median(e_)); sg.append(np.median(g_))
        for i, nm in enumerate(names):
            s.append(f'<text x="{X(i):.1f}" y="{Hc - B + 16}" class="tick" text-anchor="middle">{nm}</text>')
        for vals, cl, nm in ((sg, 'c2', 'σ que da el receptor'), (el, 'c1', '|error − sesgo de sesión|')):
            pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(vals))
            s.append(f'<polyline points="{pts}" class="{cl} line" fill="none"/>')
            for i, v in enumerate(vals):
                s.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="5" class="{cl} dot"><title>{gname} · {names[i]} s · {nm}: {f2(v)} m</title></circle>')
    s.append(f'<text x="{W - 12}" y="{Hc - 4}" class="tick" text-anchor="end">segundos desde que la antena salió del último techo · mediana (m)</text>')
    s.append('</svg>')
    return '\n'.join(s)


def trans_row(name, r, extra=''):
    tr = [x for x in r['transitions'] if x['kind'] in ('entry', 'exit')]
    wc = max((x['cor_max'] for x in tr), default=None)
    we = max((x['err_max'] for x in tr), default=None)
    return (f'<td class="num">{f2(r["p95"])}</td><td class="num">{f2(r["max"])}</td>'
            f'<td class="num">{len(tr)}</td><td class="num">{f2(wc)}</td><td class="num">{f2(we)}</td>'
            f'<td class="num">{f2(r["cor_p99"])}</td><td class="num">{f2(100 * r["cor_over"] / r["duration"], 1)}</td>{extra}')


FINAL = 'p'          # the lot with the final code (ambiguous anchors, scale held for biased sources)


def main():
    K = json.load(open(H / 'arbiter/tr_arbk.json'))
    I = json.load(open(H / 'arbiter/tr_arbi.json'))
    J = json.load(open(H / 'arbiter/tr_arbj.json'))
    N = json.load(open(H / 'arbiter/tr_arbn.json'))
    # runs whose recording stopped early are left out (arb_transitions.py's cover)
    L = {t: {r: v for r, v in json.load(open(H / f'arbiter/tr_arb{t}.json')).items() if v.get('cover', 1.0) >= 0.97}
         for t in ('o', 'p', 'q')}
    F = L[FINAL]
    G = json.load(open(H / 'analysis/gnss_predict/gnss_predict.json'))
    E = np.load(H / 'analysis/gnss_predict/gnss_predict_epochs.npz')
    rms = lambda t, c: L[t].get(f'arb_{t}_{c}', {}).get('rms')  # noqa: E731
    vo = {c: dict(arb=F[f'arb_{FINAL}_{c}']['rms'], tch=TCH.get(c), hyb=HYB.get(c)) for c, _ in OLD}
    vn = {c: dict(arb=F[f'arb_{FINAL}_{c}']['rms'], tch=N.get('tch_' + c, {}).get('rms'),
                  hyb=N.get('hybrid_' + c, {}).get('rms')) for c, _ in NEW}
    rows_old = []
    for c, name in OLD:
        best = min(v for v in vo[c].values() if v)
        cell = lambda v: f'<td class="num{" best" if v and abs(v - best) < 1e-9 else ""}">{f2(v)}</td>'  # noqa: E731,B023
        rng = sorted([I['arb_i_' + c]['rms'], J['arb_j_' + c]['rms'], K['arb_k_' + c]['rms']])
        rows_old.append(f'<tr><th scope="row">{name}</th>{cell(vo[c]["hyb"])}{cell(vo[c]["tch"])}'
                        f'<td class="num dim">{f2(K["arb_k_" + c]["rms"])}</td>{cell(vo[c]["arb"])}'
                        f'<td class="num dim">{f2(rng[0])}–{f2(rng[-1])}</td><td class="num dim">{f2(NOCAP.get(c))}</td>'
                        + trans_row(name, F[f'arb_{FINAL}_{c}']) + '</tr>')
    rows_new = []
    for c, name in NEW:
        best = min(v for v in vn[c].values() if v)
        cell = lambda v: f'<td class="num{" best" if v and abs(v - best) < 1e-9 else ""}">{f2(v)}</td>'  # noqa: E731,B023
        rows_new.append(f'<tr><th scope="row">{name}</th>{cell(vn[c]["hyb"])}{cell(vn[c]["tch"])}'
                        f'<td class="num dim">{f2(N["arb_n_" + c]["rms"])}</td><td class="num dim">{f2(rms("o", c))}</td>'
                        f'{cell(vn[c]["arb"])}<td class="num dim">{f2(rms("q", c))}</td>'
                        + trans_row(name, F[f'arb_{FINAL}_{c}']) + '</tr>')
    ka = [vo[c]['arb'] for c, _ in OLD]; ta = [vo[c]['tch'] for c, _ in OLD]
    kk = [K['arb_k_' + c]['rms'] for c, _ in OLD]
    kn = [vn[c]['arb'] for c, _ in NEW]; tn = [vn[c]['tch'] for c, _ in NEW if vn[c]['tch']]
    hn = [vn[c]['hyb'] for c, _ in NEW if vn[c]['hyb']]
    nn = [N['arb_n_' + c]['rms'] for c, _ in NEW]
    stats = dict(STAT_ARB_OLD_MEAN=f2(np.mean(ka)), STAT_TCH_OLD_MEAN=f2(np.mean(ta)),
                 STAT_ARB_OLD_MED=f2(np.median(ka)), STAT_TCH_OLD_MED=f2(np.median(ta)),
                 STAT_ARBK_OLD_MEAN=f2(np.mean(kk)), STAT_ARBK_OLD_MED=f2(np.median(kk)),
                 STAT_ARB_NEW_MEAN=f2(np.mean(kn)), STAT_TCH_NEW_MEAN=f2(np.mean(tn)) if tn else '–',
                 STAT_HYB_NEW_MEAN=f2(np.mean(hn)) if hn else '–', STAT_ARBN_NEW_MEAN=f2(np.mean(nn)),
                 STAT_ARB_NEW_MED=f2(np.median(kn)), STAT_TCH_NEW_MED=f2(np.median(tn)) if tn else '–')
    # GNSS per sequence
    gl = []
    for s_ in ['p00', 'p01', 'p02', 'p03', 'gi1', 'gi2', 'gb1', 'gc1']:
        r = G['sequences'][s_]
        b = r['session_bias']
        gl.append(f'<tr><th scope="row">{r["name"]}</th><td class="num">{f2(100 * r["roof"], 0)} %</td>'
                  f'<td class="num">{f2(r["open_err_median"])}</td><td class="num">{f2(r["open_sig_median"])}</td>'
                  f'<td class="num">{f2(math.hypot(*b))} <span class="dim">({f2(b[0], 1)}, {f2(b[1], 1)})</span></td>'
                  f'<td class="num">{f2(100 * r["nees_over"], 0)} %</td><td class="num">{f2(100 * r["nees_local_over"], 0)} %</td>'
                  f'<td class="num">{f2(r["roof_err_median"], 1)}</td><td class="num">{f2(r["roof_sig_median"], 1)}</td>'
                  f'<td class="num">{f2(r.get("cn0_los"), 0)} / {f2(r.get("cn0_nlos"), 0)}</td></tr>')
    # covariance models (mean NLL over the held-out sequences, mean coverage)
    cov_rows = []
    labels = {'reported': 'σ del receptor tal cual', 'reported_scaled': 'σ del receptor × factor',
              'map': '+ entorno del mapa 3D (cielo tapado, techo, tiempo desde el techo)',
              'receiver': '+ datos del receptor (C/N0, satélites, HDOP, fracción NLOS)',
              'receiver_map': '+ entorno y receptor'}
    for key, kname in (('err', 'error total'), ('e_loc', 'error − sesgo de sesión'), ('e_loc_sig<4', 'error − sesgo, fixes con σ < 4 m')):
        for grp, gname in (('all', '8 secuencias'), ('new', '4 del 13-11')):
            for m, lab in labels.items():
                k = f'{key}/{grp}/{m}'
                if k not in G['covariance']:
                    continue
                r = G['covariance'][k]
                cov_rows.append(f'<tr><td>{kname}</td><td>{gname}</td><td>{lab}</td>'
                                f'<td class="num">{f2(np.mean([v["nll"] for v in r.values()]))}</td>'
                                f'<td class="num">{f2(100 * np.mean([v["cover95"] for v in r.values()]), 0)} %</td>'
                                f'<td class="num dim">{f2(100 * min(v["cover95"] for v in r.values()), 0)}–{f2(100 * max(v["cover95"] for v in r.values()), 0)} %</td></tr>')
    place_rows = []
    for k, r in G['place'].items():
        place_rows.append(f'<tr><td>{k}</td><td>{"misma sesión" if r["same_session"] else "días distintos"}</td>'
                          f'<td class="num">{r["cells"]}</td><td class="num">{f2(r["mag_median"])}</td>'
                          f'<td class="num">{f2(r["diff_median"])}</td><td class="num">{f2(r["cos_median"])}</td>'
                          f'<td class="num">{f2(100 * r["explained"], 0)} %</td></tr>')
    tpl = open(REP / 'valoracion_tpl.html').read()
    rep = {'DOT_OLD': dot_plot(OLD, vo, 'Error RMS de los 16 casos anteriores'),
           'DOT_NEW': dot_plot(NEW, vn, 'Error RMS de las secuencias del 13-11'),
           'ROWS_OLD': '\n'.join(rows_old), 'ROWS_NEW': '\n'.join(rows_new), 'GNSS_ROWS': '\n'.join(gl),
           'EXIT': exit_chart(E), 'COV_ROWS': '\n'.join(cov_rows), 'PLACE_ROWS': '\n'.join(place_rows), **stats}
    for run_case, emax in (('gi1_indoor', 8.0), ('gb1_indoor', 8.0)):
        series = [(f'hybrid_{run_case}', 'c3', 'Híbrido'), (f'tch_{run_case}', 'c2', 'TCH'),
                  (f'arb_{FINAL}_{run_case}', 'c1', 'Árbitro')]
        series = [x for x in series if (ON / f'{x[0]}_pose.csv').exists()]
        rep['TS_' + run_case.upper()] = time_series(series, emax, f'Error en el tiempo, {run_case}')
    html = tpl
    for k, v in rep.items():
        html = html.replace('{{' + k + '}}', v)
    (REP / 'valoracion_arbitro.html').write_text(html)
    print({k: v for k, v in stats.items()})


if __name__ == '__main__':
    main()
