#!/usr/bin/env python3
"""Fits inout_sim's data-driven GNSS model (inout_sim/gnss_model.py) to the URJC recordings and
checks it by simulation, leaving one sequence out.

Data: gnss_predict.py's per-epoch file (<dir>/gnss_predict_epochs.npz: reported sigma, error,
error without the session bias, roof, time since the roof, sky blocked) and gnss_predict.json
(session biases). Two receiver configurations: "urjc_data" (the u-blox as on 2026-11-13: gi1, gi2,
gb1, gc1) and "urjc_data_jan" (as in two_floors, January: p00-p03).

Fit, per configuration:
  sigma: the deterministic sigma model (roof curve, outside vs sky, exit decay) run along the
    recorded roof/sky sequences, least squares in log sigma; its AR(1) perturbation from the
    residuals (lag-1 s correlation, deviation);
  local error: k (its deviation over sigma: roof curve, exit, outside vs sky) by Gaussian maximum
    likelihood of the error without the session bias; the correlation times (roof, outside) of
    the normalized error u = e / (k sigma) from its lag-1 s correlation (at most TAU_MAX);
  session bias: the deviation of the 8 sessions' biases (pooled: too few per configuration); its
    drift within a session is set, not fitted (two sessions in one morning: gb1 3.7 m, gc1 1.0 m
    six minutes later).
Check: for each sequence of the configuration, the model fitted on the others drives N simulated
receivers along its recorded roof/sky; compared with the recording: log sigma (correlation,
median |log ratio|), |error - session bias| and its ratio to sigma (median, 90 %), the share of
fixes outside the receiver's 99 % ellipse (NEES > 9.21) with and without the session bias, and
the transient after leaving a roof.

Writes <out>/gnss_model_fit.json, the profiles' parameters (to paste into
inout_sim/config/gnss_profiles.yaml with --write) and <out>/gnss_model_check_<seq>.npz (real and
simulated series for the figures).
usage: gnss_model_fit.py <gnss_predict dir> <out dir> [--write <gnss_profiles.yaml>] [--n 50]
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize

# inout_sim (the model): installed in the sourced workspace, or next to this repository in src/
try:
    from inout_sim.gnss_model import DataDrivenGnss
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'inout_sim'))
    from inout_sim.gnss_model import DataDrivenGnss  # noqa: E402

GROUPS = {'urjc_data': ['gi1', 'gi2', 'gb1', 'gc1'], 'urjc_data_jan': ['p00', 'p01', 'p02', 'p03']}
FIXED = dict(bias_drift_sigma=1.5, bias_drift_tau=900.0)
TAU_MAX = 600.0     # s: longer correlations are not resolved by sequences of 4-8 minutes
SIG_KEYS = ['s_in_max', 'in_onset', 'in_tau', 's_open', 'sky_gain', 'out_tau']
K_KEYS = ['k_in_max', 'k_exit', 'k_open', 'k_sky']


def load(E, s):
    return dict(t=E[s + '_t'], sig=E[s + '_sig'], e=E[s + '_err'], el=E[s + '_e_loc'], roof=E[s + '_roof'].astype(bool),
                sky=E[s + '_sky_blocked'], valid=E[s + '_valid'].astype(bool))


def det_run(P, D):
    """The model's deterministic sigma and k along a recording (DataDrivenGnss.targets)."""
    m = DataDrivenGnss(dict(P, bias_sigma=0.0), np.random.default_rng(0))
    sig, k = np.zeros(len(D['t'])), np.zeros(len(D['t']))
    last = D['t'][0] - 1.0
    for i, (t, roof, sky) in enumerate(zip(D['t'], D['roof'], D['sky'])):
        sig[i], k[i], _ = m.targets(max(t - last, 1e-3), bool(roof), float(sky))
        last = t
    return sig, k


def fit(DS, biases):
    P = dict(s_in_max=15.0, in_onset=5.0, in_tau=30.0, s_open=1.0, sky_gain=0.5, out_tau=15.0,
             k_in_max=1.5, k_exit=1.0, k_open=0.3, k_sky=1.0, tau_roof=30.0, tau_out=30.0,
             log_sigma=0.3, log_tau=10.0, **FIXED)
    lo = dict(s_in_max=1.0, in_onset=0.0, in_tau=1.0, s_open=0.2, sky_gain=-3.0, out_tau=1.0)
    hi = dict(s_in_max=80.0, in_onset=60.0, in_tau=300.0, s_open=10.0, sky_gain=5.0, out_tau=200.0)

    def obj_sig(x):
        Q = dict(P, **dict(zip(SIG_KEYS, x)))
        if any(not (lo[k] <= Q[k] <= hi[k]) for k in SIG_KEYS):
            return 1e9
        r = []
        for D in DS:
            s, _ = det_run(Q, D)
            r.append((np.log(D['sig']) - np.log(s))[D['valid']])
        return float(np.mean(np.concatenate(r) ** 2))
    x = minimize(obj_sig, [P[k] for k in SIG_KEYS], method='Nelder-Mead',
                 options=dict(maxiter=3000, xatol=1e-3, fatol=1e-5)).x
    P.update(zip(SIG_KEYS, map(float, x)))
    # sigma's perturbation: AR(1) of the log residual
    res, lag = [], []
    for D in DS:
        s, _ = det_run(P, D)
        r = np.log(D['sig']) - np.log(s)
        res.append(r)
        lag.append(np.c_[r[:-1], r[1:]])
    res, lag = np.concatenate(res), np.concatenate(lag)
    phi = float(np.clip(np.corrcoef(lag.T)[0, 1], 0.05, 0.999))
    P['log_sigma'] = float(np.std(res))
    P['log_tau'] = float(-1.0 / np.log(phi))
    # k: Gaussian likelihood of the error without the session bias, deviation k sigma per axis
    def obj_k(x):
        Q = dict(P, **dict(zip(K_KEYS, x)))
        if min(x) <= 0.01:
            return 1e9
        nll = []
        for D in DS:
            _, k = det_run(Q, D)
            v = (k * D['sig']) ** 2
            e2 = np.sum(D['el'] ** 2, 1)
            nll.append((np.log(v) + e2 / (2 * v))[D['valid']])
        return float(np.mean(np.concatenate(nll)))
    x = minimize(obj_k, [P[k] for k in K_KEYS], method='Nelder-Mead', options=dict(maxiter=3000)).x
    P.update(zip(K_KEYS, map(float, x)))
    # correlation times of the normalized local error, roof and outside
    for key, sel in (('tau_roof', True), ('tau_out', False)):
        a, b = [], []
        for D in DS:
            _, k = det_run(P, D)
            u = D['el'] / (k * D['sig'])[:, None]
            m = (D['roof'][1:] == sel) & (D['roof'][:-1] == sel) & (np.diff(D['t']) < 1.5)
            a.append(u[:-1][m])
            b.append(u[1:][m])
        a, b = np.concatenate(a), np.concatenate(b)
        rho = float(np.clip(np.sum(a * b) / np.sum(a * a), 0.05, 0.999))
        P[key] = float(min(-1.0 / np.log(rho), TAU_MAX))
    P['bias_sigma'] = float(np.sqrt(np.mean(np.square(biases))))
    return P


def stats(D, sig, e_loc, e):
    out = {}
    nees = lambda x: np.sum(x ** 2, 1) / sig ** 2  # noqa: E731
    out['sig_median'] = float(np.median(sig))
    out['eloc_median'] = float(np.median(np.hypot(*e_loc.T)))
    out['eloc_p90'] = float(np.percentile(np.hypot(*e_loc.T), 90))
    out['ratio_median'] = float(np.median(np.hypot(*e_loc.T) / sig))
    out['nees_over'] = float(np.mean(nees(e) > 9.21))
    out['nees_loc_over'] = float(np.mean(nees(e_loc) > 9.21))
    return out


def transient(D, sig, el):
    t_out = np.full(len(D['t']), np.inf)
    last = None
    for i in range(len(D['t'])):
        if D['roof'][i]:
            last = D['t'][i]
        elif last is not None:
            t_out[i] = D['t'][i] - last
    rows = []
    for a, b in ((0, 5), (5, 15), (15, 30), (30, 60), (60, 121)):
        m = (t_out >= a) & (t_out < b)
        rows.append((float(np.median(np.hypot(*el[m].T))) if m.any() else None,
                     float(np.median(sig[m])) if m.any() else None, int(m.sum())))
    return rows


def main():
    args = sys.argv[1:]
    write = None
    if '--write' in args:
        i = args.index('--write'); write = args[i + 1]; del args[i:i + 2]
    N = 50
    if '--n' in args:
        i = args.index('--n'); N = int(args[i + 1]); del args[i:i + 2]
    src, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    E = np.load(src / 'gnss_predict_epochs.npz')
    J = json.load(open(src / 'gnss_predict.json'))
    allb = np.array([J['sequences'][s]['session_bias'] for g in GROUPS.values() for s in g])
    result = {}
    for name, seqs in GROUPS.items():
        DS = {s: load(E, s) for s in seqs}
        P = fit(list(DS.values()), allb)
        print(f'{name}: ' + ', '.join(f'{k} {v:.3g}' for k, v in P.items()), flush=True)
        check = {}
        for s in seqs:
            Q = fit([DS[o] for o in seqs if o != s], allb)
            D = DS[s]
            sd, _ = det_run(Q, D)
            real = stats(D, D['sig'], D['el'], D['e'])
            sims, sig_s, el_s, e_s = [], [], [], []
            for n in range(N):
                m = DataDrivenGnss(Q, np.random.default_rng(1000 + n))
                rows, last = [], D['t'][0] - 1.0
                for t, roof, sky in zip(D['t'], D['roof'], D['sky']):
                    rows.append(m.step(max(t - last, 1e-3), bool(roof), float(sky)))
                    last = t
                e = np.array([r[0] for r in rows]); sg = np.array([r[1] for r in rows]); el = np.array([r[3] for r in rows])
                sims.append(stats(D, sg, el, e))
                if n < 5:
                    sig_s.append(sg); el_s.append(el); e_s.append(e)
            sim = {k: float(np.median([x[k] for x in sims])) for k in sims[0]}
            sim_rng = {k: [float(np.percentile([x[k] for x in sims], 10)), float(np.percentile([x[k] for x in sims], 90))]
                       for k in sims[0]}
            lr = np.log(D['sig']) - np.log(sd)
            check[s] = dict(real=real, sim=sim, sim_p10_p90=sim_rng,
                            log_sigma_corr=float(np.corrcoef(np.log(D['sig']), np.log(sd))[0, 1]),
                            log_sigma_med_abs=float(np.median(np.abs(lr))),
                            transient_real=transient(D, D['sig'], D['el']),
                            transient_sim=transient(D, np.median(sig_s, 0), el_s[0]))
            np.savez(out / f'gnss_model_check_{s}.npz', t=D['t'], roof=D['roof'], sky=D['sky'], sig=D['sig'],
                     el=D['el'], e=D['e'], sig_det=sd, sig_sim=np.array(sig_s), el_sim=np.array(el_s), e_sim=np.array(e_s))
            print(f"  {s}: log sigma corr {check[s]['log_sigma_corr']:.2f}, |log ratio| med {check[s]['log_sigma_med_abs']:.2f} | "
                  f"sigma med real {real['sig_median']:.2f} sim {sim['sig_median']:.2f} | |e-b| med {real['eloc_median']:.2f} / "
                  f"{sim['eloc_median']:.2f}, p90 {real['eloc_p90']:.1f} / {sim['eloc_p90']:.1f} | ratio {real['ratio_median']:.2f} / "
                  f"{sim['ratio_median']:.2f} | NEES>9.21 {100 * real['nees_over']:.0f} / {100 * sim['nees_over']:.0f} % "
                  f"(without bias {100 * real['nees_loc_over']:.0f} / {100 * sim['nees_loc_over']:.0f})", flush=True)
        result[name] = dict(params=P, check=check)
    json.dump(result, open(out / 'gnss_model_fit.json', 'w'), indent=1)
    if write:
        text = open(write).read()
        marker = '# --- data-driven profiles (gnss_model_fit.py) ---'
        text = text.split(marker)[0].rstrip() + '\n\n' + marker + '\n'
        for name, r in result.items():
            seqs = ' '.join(GROUPS[name])
            text += (f'\n{name}:\n  # fitted to the URJC recordings {seqs} (gnss_model_fit.py); model in '
                     f'inout_sim/gnss_model.py\n  type: data\n  rate: 1.0\n  env_grid: urjc_gnss_env.npz\n')
            text += ''.join(f'  {k}: {v:.4g}\n' for k, v in r['params'].items())
        open(write, 'w').write(text)
        print(f'wrote {write}')


if __name__ == '__main__':
    main()
