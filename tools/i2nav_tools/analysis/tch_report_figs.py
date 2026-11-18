#!/usr/bin/env python3
"""Figures of the TCH localizer report (light and dark PNGs).

  tch_check_{light,dark}.png   increment variance of each source against the lag: true (ground
                               truth) and the three-cornered-hat estimate; the proposal's R = C/2
  tch_results_{light,dark}.png RMS error per scenario: TchLocalizer, HybridLocalizer, AMCL, GNSS
  tch_series_<data>_{light,dark}.png  error over time of one run, with the sources in use

usage: tch_report_figs.py <tch dir> <out dir> [results json] [<tch run>:<hybrid run>:<data> ...]
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THEMES = {
    'light': dict(bg='#fbfbf9', fg='#1d1f22', fg2='#4f535a', grid='#dcdfd9',
                  s=['#2a78d6', '#eb6834', '#1baf7a', '#eda100'], band='#e8eef3', band2='#f6ead9'),
    'dark': dict(bg='#17181b', fg='#ecebe7', fg2='#b4b3ad', grid='#2f3136',
                 s=['#3987e5', '#d95926', '#199e70', '#c98500'], band='#1f2933', band2='#2e2619'),
}


def style(ax, th):
    ax.set_facecolor(th['bg'])
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(th['grid'])
    ax.tick_params(colors=th['fg2'], labelsize=9)
    ax.grid(True, color=th['grid'], lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(th['fg'])
    ax.xaxis.label.set_color(th['fg2'])
    ax.yaxis.label.set_color(th['fg2'])


def fig_check(T, out):
    res = json.load(open(T / 'check/tch_check.json'))
    sets = [('b01_full', 'i2Nav building01 (real)'), ('campus_f9p', 'Simulación campus, F9P')]
    names = [('odom', 'Odometría + giróscopo'), ('amcl', 'AMCL'), ('gnss', 'GNSS')]
    for tn, th in THEMES.items():
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), facecolor=th['bg'])
        for r, (key, title) in enumerate(sets):
            rows = res[key]['healthy']
            L = np.array([x['lag'] for x in rows])
            for c, (src, label) in enumerate(names):
                ax = axes[r, c]
                style(ax, th)
                tv = np.array([x[src]['true'] for x in rows])
                tc = np.array([x[src]['tch'] for x in rows])
                ax.plot(L, tv, '-', color=th['s'][0], lw=2, label='real (ground truth)')
                pos = tc > 0
                ax.plot(L[pos], tc[pos], 'o', color=th['s'][1], ms=7, mec=th['bg'], mew=1.5,
                        label='estimación TCH')
                lo = min(tv.min(), tc[pos].min() if pos.any() else tv.min()) / 3
                if (~pos).any():
                    ax.plot(L[~pos], np.full((~pos).sum(), lo), 'x', color=th['s'][1], ms=8, mew=2,
                            label='TCH negativa')
                if src in ('amcl', 'gnss'):
                    a = rows[0][src]['abs']
                    ax.axhline(a, color=th['s'][2], lw=1.5, ls='--',
                               label='varianza del error absoluto (lo que R debe cubrir)')
                    ax.plot([1], [rows[0][src]['tch'] / 2], 's', color=th['s'][3], ms=7,
                            mec=th['bg'], mew=1.5, label='propuesta: R = C(1 s)/2')
                ax.set_xscale('log')
                ax.set_yscale('log')
                ax.set_xticks([1, 2, 5, 10, 20, 40])
                ax.set_xticklabels(['1', '2', '5', '10', '20', '40'])
                if r == 1:
                    ax.set_xlabel('ventana (s)')
                if c == 0:
                    ax.set_ylabel(f'{title}\nvarianza por eje (m²)', fontsize=9)
                if r == 0:
                    ax.set_title(label, fontsize=11, loc='left')
        h, lab = [], []
        for ax in axes.ravel():
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
        leg = fig.legend(h, lab, loc='lower center', ncol=3, frameon=False, fontsize=9)
        for t in leg.get_texts():
            t.set_color(th['fg'])
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(out / f'tch_check_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)


def fig_results(R, out):
    rows = R['rows']
    labels = [r['label'] for r in rows]
    methods = [('tch', 'TchLocalizer'), ('hybrid', 'HybridLocalizer'), ('amcl', 'AMCL solo'),
               ('gnss', 'GNSS crudo')]
    for tn, th in THEMES.items():
        fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.4), facecolor=th['bg'])
        style(ax, th)
        y = np.arange(len(rows))[::-1]
        hgt = 0.19
        for k, (m, ml) in enumerate(methods):
            v = np.array([r.get(m, np.nan) if r.get(m) is not None else np.nan for r in rows], float)
            ax.barh(y + (1.5 - k) * hgt, v, height=hgt * 0.88, color=th['s'][k], label=ml,
                    edgecolor=th['bg'], linewidth=0.8)
            if m == 'tch':
                for yy, vv in zip(y, v):
                    if np.isfinite(vv):
                        ax.text(vv * 1.08, yy + 1.5 * hgt, f'{vv:.2f}', va='center', fontsize=8,
                                color=th['fg'])
        ax.set_xscale('log')
        ax.set_xlim(0.03, 150)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
        ax.set_xticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10', '20', '50', '100'])
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9, color=th['fg'])
        ax.set_xlabel('error de posición, RMS (m, escala log)')
        ax.grid(axis='y', visible=False)
        leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
                        fontsize=9)
        for t in leg.get_texts():
            t.set_color(th['fg'])
        fig.tight_layout()
        fig.savefig(out / f'tch_results_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)


def fig_series(T, out, run_tch, run_hyb, data):
    def err(D, pose):
        gt = D['gt']
        t = pose['t']
        g = np.stack([np.interp(t, gt[:, 0], gt[:, 1]), np.interp(t, gt[:, 0], gt[:, 2])], 1)
        return t, np.hypot(pose['x'] - g[:, 0], pose['y'] - g[:, 1])

    D = np.load(T / f'online/{run_tch}.npz')
    pt = np.genfromtxt(T / f'online/{run_tch}_pose.csv', delimiter=',', names=True)
    ph = np.genfromtxt(T / f'online/{run_hyb}_pose.csv', delimiter=',', names=True)
    t0 = D['gt'][0, 0]
    tt, et = err(D, pt)
    th_, eh = err(D, ph)
    am = D['amcl']
    ta = am[:, 0]
    gt = D['gt']
    ea = np.hypot(am[:, 1] - np.interp(ta, gt[:, 0], gt[:, 1]), am[:, 2] - np.interp(ta, gt[:, 0], gt[:, 2]))
    cov = D['covered']
    for tn, th in THEMES.items():
        fig, (ax, ab) = plt.subplots(2, 1, figsize=(11, 4.8), facecolor=th['bg'], sharex=True,
                                     gridspec_kw=dict(height_ratios=[4, 1]))
        style(ax, th)
        style(ab, th)
        c = cov[:, 1] > 0.5
        edges = np.flatnonzero(np.diff(np.r_[0, c.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(cov[a, 0] - t0, cov[min(b, len(cov) - 1), 0] - t0, color=th['band'], lw=0)
        ax.plot(ta - t0, ea, color=th['s'][2], lw=1.2, label='AMCL alojado (con re-sembrado del TCH)')
        ax.plot(th_ - t0, eh, color=th['s'][1], lw=1.6, label='HybridLocalizer')
        ax.plot(tt - t0, et, color=th['s'][0], lw=2, label='TchLocalizer')
        ax.set_yscale('log')
        ax.set_ylim(0.02, 100)
        ax.set_ylabel('error (m, log)')
        leg = ax.legend(loc='upper left', ncol=3, frameon=False, fontsize=9)
        for t in leg.get_texts():
            t.set_color(th['fg'])
        # sources in use
        ab.fill_between(pt['t'] - t0, 1, 2, where=pt['amcl_status'] == 0, color=th['s'][2], lw=0,
                        step='post')
        ab.fill_between(pt['t'] - t0, 0, 1, where=pt['gnss_status'] == 0, color=th['s'][3], lw=0,
                        step='post')
        ab.set_yticks([0.5, 1.5])
        ab.set_yticklabels(['GNSS en uso', 'AMCL en uso'], fontsize=9, color=th['fg'])
        ab.set_ylim(0, 2)
        ab.grid(False)
        ab.set_xlabel('tiempo (s); en gris, antena bajo techo')
        fig.tight_layout()
        fig.savefig(out / f'tch_series_{data}_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)


def main():
    T, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_check(T, out)
    if len(sys.argv) > 3:
        fig_results(json.load(open(sys.argv[3])), out)
    for arg in sys.argv[4:]:
        run_tch, run_hyb, data = arg.split(':')
        fig_series(T, out, run_tch, run_hyb, data)


if __name__ == '__main__':
    main()
