#!/usr/bin/env python3
"""Figures of the second TCH report (N sources): GNSS bias estimated against the true error, and
the wheels' longitudinal increment covariance estimated with a wrong prior, with and without the
LiDAR odometry, and the error around the online kidnappings (tchK runs). Light and dark PNGs.

usage: tch_report_figs2.py <tch dir> <out dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tch_report_figs import THEMES, style  # noqa: E402
from tch_estimates import true_gnss  # noqa: E402


def fig_bias(T, out, name='b01_indoor', tag='fin2E'):
    D = np.load(T / f'data/{name}.npz')
    p = np.genfromtxt(T / f'replay/{tag}/{name}_pose.csv', delimiter=',', names=True)
    t, err, ses, mp, sig = true_gnss(D)
    t0 = D['gt'][0, 0]
    est = np.stack([np.interp(t, p['t'], p['bsx'] + p['bmx']), np.interp(t, p['t'], p['bsy'] + p['bmy'])], 1)
    on = np.interp(t, p['t'], (p['amcl_status'] == 0).astype(float)) > 0.5
    for tn, th in THEMES.items():
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), facecolor=th['bg'], sharex=True)
        for k, ax in enumerate(axes):
            style(ax, th)
            ax.fill_between(t - t0, -8, 8, where=on, color=th['band'], lw=0, step='mid')
            ax.plot(t - t0, err[:, k], '.', ms=2.5, color=th['s'][3], label='error real del GNSS')
            ax.plot(t - t0, est[:, k], '-', lw=1.8, color=th['s'][0], label='sesgo estimado (sesión + multipath)')
            ax.set_ylim(-6, 6)
            ax.set_ylabel(('este' if k == 0 else 'norte') + ' (m)')
        axes[1].set_xlabel('tiempo (s); en gris, AMCL en uso')
        leg = axes[0].legend(loc='upper right', ncol=2, frameon=False, fontsize=9, markerscale=4)
        for x in leg.get_texts():
            x.set_color(th['fg'])
        fig.tight_layout()
        fig.savefig(out / f'tch2_bias_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)


def fig_prior(T, out):
    cases = [('b01_full', 4.9e-4), ('pk_full', 4.7e-4)]
    priors = ['4e-5', '4e-4', '4e-3']
    for tn, th in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=th['bg'], sharey=True)
        for ax, (n, truth) in zip(axes, cases):
            style(ax, th)
            x = np.arange(len(priors))
            for L, c, lab, off in ((0, th['s'][1], 'sin LiDAR', -0.15), (1, th['s'][0], 'con LiDAR', 0.15)):
                v = []
                for pr in priors:
                    e = np.genfromtxt(T / f'replay/prior/{n}_{pr}_{L}_epochs.csv', delimiter=',', names=True)
                    v.append(np.median(e['C_wheels_long'][len(e) // 2:]))
                ax.bar(x + off, v, width=0.3, color=c, label=lab, edgecolor=th['bg'])
            pv = [float(p) * 1.25 for p in priors]
            ax.plot(x, pv, 'o', color=th['fg2'], ms=6, label='prior (por ventana)')
            ax.axhline(truth, color=th['s'][2], ls='--', lw=1.5, label='verdad (ground truth)')
            ax.set_yscale('log')
            ax.set_xticks(x)
            ax.set_xticklabels(['prior ÷10', 'prior bueno', 'prior ×10'])
            ax.set_title(n, loc='left', fontsize=11)
        axes[0].set_ylabel('varianza longitudinal\nde las ruedas (m² / época)')
        h, l = axes[0].get_legend_handles_labels()
        leg = fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9)
        for x_ in leg.get_texts():
            x_.set_color(th['fg'])
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(out / f'tch2_prior_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)


def fig_kidnap(T, out):
    runs = [('tchK330_b01_full', 'building01 (F9P)'), ('tchK280_pk_full', 'parking00 (F9P)'),
            ('tchK150_campus_f9p', 'sim campus (F9P)')]
    for tn, th in THEMES.items():
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), facecolor=th['bg'], sharey=True)
        for ax, (run, title) in zip(axes, runs):
            style(ax, th)
            D = np.load(T / f'online/{run}.npz')
            gt, gn = D['gt'], D['gnss']
            p = np.genfromtxt(T / f'online/{run}_pose.csv', delimiter=',', names=True)
            st = np.load(T / f'online/{run}_status.npy')
            err = np.hypot(p['x'] - np.interp(p['t'], gt[:, 0], gt[:, 1]),
                           p['y'] - np.interp(p['t'], gt[:, 0], gt[:, 2]))
            ok = (p['t'] >= gt[0, 0]) & (p['t'] <= gt[-1, 0])
            tk = p['t'][ok][np.argmax(err[ok] > 5)]
            tr = st[(st[:, 29] > 0) & (st[:, 0] >= tk), 0][0]
            m = ok & (p['t'] > tk - 30) & (p['t'] < tk + 150)
            # no GNSS fix within 1.5 s: shaded
            tt = p['t'][m]
            gap = np.array([np.min(np.abs(gn[:, 0] - x)) > 1.5 for x in tt])
            ax.fill_between(tt - tk, 0.03, 60, where=gap, color=th['band'], lw=0, step='mid')
            ax.plot(tt - tk, np.maximum(err[m], 0.03), '-', lw=1.6, color=th['s'][0])
            ax.axvline(0, color=th['s'][1], lw=1.2, ls='--')
            ax.axvline(tr - tk, color=th['s'][2], lw=1.2, ls='--')
            ax.text(tr - tk + 2, 15, f'reinicio\n+{tr - tk:.0f} s', color=th['s'][2], fontsize=9)
            ax.set_yscale('log')
            ax.set_ylim(0.03, 60)
            ax.set_title(title, loc='left', fontsize=11)
            ax.set_xlabel('s desde el secuestro')
        axes[0].set_ylabel('error de posición (m)')
        fig.tight_layout()
        fig.savefig(out / f'tch2_kidnap_{tn}.png', dpi=150, facecolor=th['bg'])
        plt.close(fig)


if __name__ == '__main__':
    T, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_bias(T, out)
    fig_prior(T, out)
    fig_kidnap(T, out)
