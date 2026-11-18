#!/usr/bin/env python3
"""Report on the simulated twin of the URJC campus (inout_sim worlds urjc_<route>, GNSS profiles
urjc_data / urjc_data_jan): fills <report dir>/gemelo_tpl.html with the model's parameters, its
check against the recordings (gnss_model_fit.json) and the arbiter on the simulated twins against
the real bags (tr_arbp.json, tr_sim.json), and writes <report dir>/gemelo_urjc.html.

usage: sim_twin_report.py [report dir]
"""

import os
import json
import math
import sys
from pathlib import Path

import numpy as np

H = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws'))
REP = Path(sys.argv[1]) if len(sys.argv) > 1 else H / 'sim/report'
NAMES = dict(gi1='gps_inout_1', gi2='gps_inout_2', gb1='gps_inout_bridge_1', gc1='gps_inout_canyon',
             p00='prueba_00', p01='prueba_01', p02='prueba_02', p03='prueba_03')
LABELS = dict(
    s_in_max=('σ máxima bajo techo', 'm'), in_onset=('retardo antes de subir bajo techo', 's'),
    in_tau=('constante de subida bajo techo', 's'), s_open=('σ a cielo abierto', 'm'),
    sky_gain=('aumento de log σ por cielo tapado', '1/fracción'), out_tau=('constante de bajada al salir', 's'),
    k_in_max=('error local / σ bajo techo (largo)', ''), k_exit=('error local / σ al salir', ''),
    k_open=('error local / σ a cielo abierto', ''), k_sky=('aumento de k por cielo tapado', '1/fracción'),
    tau_roof=('correlación del error local bajo techo', 's'), tau_out=('correlación del error local fuera', 's'),
    log_sigma=('perturbación de log σ', ''), log_tau=('correlación de la perturbación', 's'),
    bias_sigma=('sesgo de sesión (desviación por eje)', 'm'), bias_drift_sigma=('deriva del sesgo (fijada)', 'm'),
    bias_drift_tau=('tiempo de la deriva (fijado)', 's'))


def f2(v, d=2):
    return '–' if v is None or (isinstance(v, float) and not math.isfinite(v)) else f'{v:.{d}f}'.replace('.', ',')


def main():
    F = json.load(open(H / 'analysis/gnss_model/gnss_model_fit.json'))
    rows_p = []
    for k, (lab, unit) in LABELS.items():
        a, b = F['urjc_data']['params'][k], F['urjc_data_jan']['params'][k]
        d = 0 if abs(a) >= 100 else 2
        rows_p.append(f'<tr><td>{lab}</td><td class="num">{f2(a, d)}</td><td class="num">{f2(b, d)}</td><td>{unit}</td></tr>')
    rows_c = []
    for g in ('urjc_data', 'urjc_data_jan'):
        for s, c in F[g]['check'].items():
            r, m, q = c['real'], c['sim'], c['sim_p10_p90']
            rows_c.append(
                f'<tr><th scope="row">{NAMES[s]}</th><td class="num">{f2(c["log_sigma_corr"])}</td>'
                f'<td class="num">{f2(r["sig_median"])} / {f2(m["sig_median"])}</td>'
                f'<td class="num">{f2(r["eloc_median"])} / {f2(m["eloc_median"])}</td>'
                f'<td class="num">{f2(r["eloc_p90"], 1)} / {f2(m["eloc_p90"], 1)}</td>'
                f'<td class="num">{f2(r["ratio_median"])} / {f2(m["ratio_median"])}</td>'
                f'<td class="num">{f2(100 * r["nees_loc_over"], 0)} / {f2(100 * m["nees_loc_over"], 0)} %</td>'
                f'<td class="num">{f2(100 * r["nees_over"], 0)} % <span class="dim">({f2(100 * q["nees_over"][0], 0)}–{f2(100 * q["nees_over"][1], 0)} %)</span></td></tr>')
    P = json.load(open(H / 'arbiter/tr_arbp.json'))
    S = json.load(open(H / 'arbiter/tr_sim.json')) if (H / 'arbiter/tr_sim.json').exists() else {}
    rows_s = []
    for r in ('gi1', 'gi2', 'gb1', 'gc1'):
        for m, lab in (('full', 'mapa completo'), ('indoor', 'mapa interior')):
            real = P.get(f'arb_p_{r}_{m}', {})
            sim = S.get(f'arb_p_s{r}_{m}', {})
            tr = lambda x: max((t['cor_max'] for t in x.get('transitions', []) if t['kind'] in ('entry', 'exit')), default=None)  # noqa: E731
            rows_s.append(f'<tr><th scope="row">{NAMES[r]} · {lab}</th><td class="num">{f2(real.get("rms"))}</td>'
                          f'<td class="num">{f2(sim.get("rms"))}</td><td class="num">{f2(real.get("p95"))}</td>'
                          f'<td class="num">{f2(sim.get("p95"))}</td><td class="num">{f2(tr(real))}</td><td class="num">{f2(tr(sim))}</td></tr>')
    tpl = (REP / 'gemelo_tpl.html').read_text()
    for k, v in dict(PARAM_ROWS='\n'.join(rows_p), CHECK_ROWS='\n'.join(rows_c), SIM_ROWS='\n'.join(rows_s)).items():
        tpl = tpl.replace('{{' + k + '}}', v)
    (REP / 'gemelo_urjc.html').write_text(tpl)
    print('wrote', REP / 'gemelo_urjc.html')


if __name__ == '__main__':
    main()
