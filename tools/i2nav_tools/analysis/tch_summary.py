#!/usr/bin/env python3
"""Summary of the TCH localizer's evaluation: online runs (TchLocalizer, HybridLocalizer), AMCL
alone (recorded open loop) and the raw GNSS, per scenario; offline replay alongside.

usage: tch_summary.py <tch dir>   (reads online/eval.json, replay/<tag>/eval.json)
writes <tch dir>/report/results.json (rows for tch_report_figs.py) and results_table.html
"""

import json
import sys
from pathlib import Path

CASES = [
    ('p00_full', 'URJC prueba_00 · mapa completo'),
    ('p00_indoor', 'URJC prueba_00 · mapa de interior'),
    ('b01_full', 'i2Nav building01 · mapa completo'),
    ('b01_indoor', 'i2Nav building01 · mapa de interior'),
    ('pk_full', 'i2Nav parking00 · mapa completo'),
    ('pk_indoor', 'i2Nav parking00 · mapa de interior'),
    ('corridor_f9p', 'Sim pasillo · F9P'),
    ('corridor_urjc', 'Sim pasillo · URJC'),
    ('corridor_gq7', 'Sim pasillo · GQ7'),
    ('campus_f9p', 'Sim campus · F9P'),
    ('campus_urjc', 'Sim campus · URJC'),
    ('campus_gq7', 'Sim campus · GQ7'),
]


def g(d, *k):
    for x in k:
        if d is None or x not in d or d[x] is None:
            return None
        d = d[x]
    return d


def fmt(v, nd=2):
    return '—' if v is None else f'{v:.{nd}f}'.replace('.', ',')


def main():
    T = Path(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else 'final'
    on = json.load(open(T / 'online/eval.json'))
    off = json.load(open(T / f'replay/{tag}/eval.json'))
    rows = []
    for key, label in CASES:
        t = on.get(f'tch_{key}')
        h = on.get(f'hybrid_{key}')
        o = off.get(key)
        rows.append(dict(
            key=key, label=label,
            tch=g(t, 'tch', 'all', 'rms'), tch_p95=g(t, 'tch', 'all', 'p95'),
            tch_max=g(t, 'tch', 'all', 'max'), tch_open=g(t, 'tch', 'open', 'rms'),
            tch_cov=g(t, 'tch', 'covered', 'rms'), tch_nees=g(t, 'nees', 'med'),
            tch_over2=g(t, 'tch', 'all', 'over2'),
            amcl_used_good=g(t, 'amcl_judge', 'used_when_good'),
            hybrid=g(h, 'tch', 'all', 'rms'), hybrid_p95=g(h, 'tch', 'all', 'p95'),
            hybrid_max=g(h, 'tch', 'all', 'max'),
            amcl=g(o, 'amcl', 'all', 'rms'), gnss=g(o, 'gnss', 'all', 'rms'),
            offline=g(o, 'tch', 'all', 'rms'), hyb_noreseed=g(o, 'hybrid', 'all', 'rms')))
    out = T / 'report'
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows=rows), open(out / 'results.json', 'w'), indent=1)
    # HTML table
    lines = ['<table>', '<thead><tr><th>Escenario</th><th class="r">TCH RMS</th><th class="r">TCH p95</th>'
             '<th class="r">TCH máx</th><th class="r">Híbrido RMS</th><th class="r">Híbrido p95</th>'
             '<th class="r">AMCL solo</th><th class="r">GNSS crudo</th><th class="r">NEES med</th>'
             '<th class="r">AMCL sano en uso</th><th class="r">TCH offline</th></tr></thead>', '<tbody>']
    for r in rows:
        best_t = r['hybrid'] is not None and r['tch'] is not None and r['tch'] < r['hybrid']
        best_h = r['hybrid'] is not None and r['tch'] is not None and r['hybrid'] < r['tch']
        used = '—' if r['amcl_used_good'] is None else f"{100 * r['amcl_used_good']:.0f} %"
        lines.append(
            f'<tr><td>{r["label"]}</td><td class="r{" best" if best_t else ""}">{fmt(r["tch"])}</td>'
            f'<td class="r">{fmt(r["tch_p95"])}</td><td class="r">{fmt(r["tch_max"], 1)}</td>'
            f'<td class="r{" best" if best_h else ""}">{fmt(r["hybrid"])}</td><td class="r">{fmt(r["hybrid_p95"])}</td>'
            f'<td class="r">{fmt(r["amcl"])}</td><td class="r">{fmt(r["gnss"])}</td>'
            f'<td class="r">{fmt(r["tch_nees"])}</td><td class="r">{used}</td>'
            f'<td class="r">{fmt(r["offline"])}</td></tr>')
    lines += ['</tbody>', '</table>']
    (out / 'results_table.html').write_text('\n'.join(lines))
    for r in rows:
        print(f"{r['label']:38s} tch {fmt(r['tch'])} (p95 {fmt(r['tch_p95'])}, max {fmt(r['tch_max'],1)})  "
              f"hyb {fmt(r['hybrid'])} (p95 {fmt(r['hybrid_p95'])})  amcl {fmt(r['amcl'])}  gnss {fmt(r['gnss'])}  "
              f"nees {fmt(r['tch_nees'])}  offline {fmt(r['offline'])}")


if __name__ == '__main__':
    main()
