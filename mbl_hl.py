#!/usr/bin/env python3
"""mbl_hl.py -- single-file, integrated code for the paper
"Learning disordered spin-chain Hamiltonians from quench dynamics".

Model: open chain  H = sum Z_i Z_{i+1} + sum h_i Z_i + g sum X_i, h_i = 0.809 + W u_i, g = 0.9 (teacher).
Data : <Z_j>(t) after quenches from n random product states.
Method: (1) 5-spin window fits on t<=1, outlier grid refit; (2) one global polish; (3) data-only retry.

Usage (python mbl_hl.py -h for all options):
  python mbl_hl.py demo      --L 8  --W 4 --seed 0          # learn one random chain
  python mbl_hl.py fisher    --L 6  --W 0.5 2 4 8 --tmax 2 5 10 --ninst 5
  python mbl_hl.py randstart --L 6  --W 0.5 2 4 8 --tmax 2 5 --ninst 3 --nstart 20
  python mbl_hl.py endtoend  --L 8  --W 4 8 --ninst 6 [--sigma 0.01]
  python mbl_hl.py all       [--quick]                         # whole suite, results in ./out/
Every subcommand prints a table and writes JSON to --out (default ./out). Results are random-instance
estimates with small samples; see the paper for the caveats. Numbers from the paper came from the
scripts in code/, so re-runs agree statistically, not instance by instance.
"""
import argparse, json, os, time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.optimize import least_squares
from scipy.sparse.linalg import expm_multiply
from scipy.stats import beta

G_TRUE, H_MEAN = 0.9, 0.809
CFG = dict(radius=2, t_loc=1.0, n_loc_times=8, n_starts=12, h_box=12.0, g_max=2.0,
           outlier_h=9.5, outlier_cost=5.0, accept_cost=1e-8, max_attempts=4)

def preset(L):
    """Data/optimizer settings used in the paper: L<=8 -> n=16,T=8,200 evals; L>=10 -> n=8,T=6,25 evals."""
    return dict(n_inputs=16, n_times=8, t_max=5.0, polish_nfev=200) if L <= 8 else \
           dict(n_inputs=8, n_times=6, t_max=5.0, polish_nfev=25)

# ------------------------------------------------------------------ model
_cache = {}
def _ops(m):
    if m not in _cache:
        x = np.arange(1 << m); z = 1 - 2 * ((x[:, None] >> np.arange(m)) & 1)
        zz = (z[:, :-1] * z[:, 1:]).sum(1).astype(float)
        r = np.repeat(x, m); c = (x[:, None] ^ (1 << np.arange(m))).ravel()
        _cache[m] = (z, zz, sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(1 << m, 1 << m)))
    return _cache[m]

class Inputs:
    """Random product states (cos(theta) uniform, phi uniform), shared by teacher and student."""
    def __init__(self, L, n, rng):
        self.L, self.n = L, n
        self.theta = np.arccos(rng.uniform(-1, 1, (n, L))); self.phi = rng.uniform(0, 2 * np.pi, (n, L))
    def states(self, sites):
        m = len(sites); bits = (np.arange(1 << m)[:, None] >> np.arange(m)) & 1
        a = np.cos(self.theta[:, sites] / 2); b = np.exp(1j * self.phi[:, sites]) * np.sin(self.theta[:, sites] / 2)
        return np.where(bits[None], b[:, None, :], a[:, None, :]).prod(2)

def observables(p, psi, times):
    """<Z_j>(t) for p=(h_1..h_m,g): flattened (n, T, m). Dense eigh for m<=8, sparse expm_multiply above."""
    m = len(p) - 1; z, zz, X = _ops(m)
    if m <= 8:
        e, v = eigh(np.diag(zz + z @ p[:m]) + p[m] * X.toarray()); a = psi @ v
        return np.stack([np.abs((a * np.exp(-1j * e * t)) @ v.T) ** 2 @ z for t in times], 1).ravel()
    t = np.asarray(times); H = sp.diags(zz + z @ p[:m]) + p[m] * X
    out = expm_multiply(-1j * H, psi.T, start=0, stop=t[-1], num=len(t) + 1, endpoint=True)[1:]
    return np.einsum("tNn,Nl->ntl", np.abs(out) ** 2, z).reshape(-1)

def teacher(L, W, rng):
    return H_MEAN + W * rng.uniform(-1, 1, L)

# ------------------------------------------------------------------ fitting
def _fit(p0, psi, times, y, nfev=200):
    m = len(p0) - 1; lb = np.r_[-CFG["h_box"] * np.ones(m), 0.0]; ub = np.r_[CFG["h_box"] * np.ones(m), CFG["g_max"]]
    return least_squares(lambda p: observables(p, psi, times) - y, np.clip(p0, lb + 1e-6, ub - 1e-6),
                         bounds=(lb, ub), method="trf", max_nfev=nfev)

def _start(m, rng):
    return np.r_[8 * rng.uniform(-1, 1, m), 0.5 + rng.random()]

def local_init(y_loc, inp, rng):
    """Stage 1. y_loc: (n, n_loc_times, L) data at t=linspace(0,t_loc,n_loc_times+1)[1:]."""
    c = CFG; L = inp.L; r = c["radius"]; ts = np.linspace(0, c["t_loc"], c["n_loc_times"] + 1)[1:]
    h0, gs, cs, win = np.zeros(L), np.zeros(L), np.zeros(L), {}
    for i in range(L):
        lo = max(0, min(i - r, L - 1 - 2 * r)); sites = list(range(lo, lo + 2 * r + 1)); m = len(sites)
        yw = y_loc[:, :, sites].reshape(-1); pw = inp.states(sites); win[i] = (lo, sites, yw, pw)
        b = min((_fit(_start(m, rng), pw, ts, yw) for _ in range(c["n_starts"])), key=lambda q: q.cost)
        h0[i], gs[i], cs[i] = b.x[i - lo], b.x[m], b.cost
    gm = float(np.median(gs)); flag = (np.abs(h0) > c["outlier_h"]) | (cs > c["outlier_cost"] * np.median(cs) + 1e-6)
    grid = np.linspace(-10, 10, 201)
    for i in np.where(flag)[0]:
        lo, sites, yw, pw = win[i]; base = np.r_[h0[sites], gm]; cost = []
        for hv in grid:
            p = base.copy(); p[i - lo] = hv; cost.append(((observables(p, pw, ts) - yw) ** 2).sum())
        h0[i] = grid[int(np.argmin(cost))]
    return h0, int(flag.sum())

def learn(y_loc, y_glob, inp, ps, rng, max_attempts=None, accept_cost=None):
    """Stage 1 + global polish, repeated (fresh random starts) until the final cost < accept_cost."""
    times = np.linspace(0, ps["t_max"], ps["n_times"] + 1)[1:]; psi = inp.states(list(range(inp.L)))
    M = max_attempts or CFG["max_attempts"]; acc = CFG["accept_cost"] if accept_cost is None else accept_cost
    first = None
    for att in range(1, M + 1):
        h0, nfl = local_init(y_loc, inp, rng)
        fit = _fit(np.r_[h0, G_TRUE], psi, times, y_glob, ps["polish_nfev"])
        if first is None: first = fit.x[:inp.L].copy()
        if fit.cost < acc: break
    return dict(h=fit.x[:inp.L], first=first, g=fit.x[inp.L], cost=fit.cost, attempts=att, h_init=h0,
                accepted=bool(fit.cost < acc))

def random_start_fit(inp, ps, y_glob, rng, n_starts):
    times = np.linspace(0, ps["t_max"], ps["n_times"] + 1)[1:]; psi = inp.states(list(range(inp.L)))
    return min((_fit(_start(inp.L, rng), psi, times, y_glob, ps["polish_nfev"]) for _ in range(n_starts)),
               key=lambda q: q.cost)

# ------------------------------------------------------------------ helpers
def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi

def fmt(k, n):
    lo, hi = cp(k, n); return f"{k}/{n} [{lo:.2f},{hi:.2f}]"

def save(args, name, obj):
    os.makedirs(args.out, exist_ok=True); path = os.path.join(args.out, name)
    json.dump(obj, open(path, "w"), indent=1); print(f"  -> {path}")

def make_instance(L, W, ps, rng, sigma=0.0):
    inp = Inputs(L, ps["n_inputs"], rng); hT = teacher(L, W, rng); pT = np.r_[hT, G_TRUE]
    psi = inp.states(list(range(L))); tl = np.linspace(0, CFG["t_loc"], CFG["n_loc_times"] + 1)[1:]
    tg = np.linspace(0, ps["t_max"], ps["n_times"] + 1)[1:]
    yl = observables(pT, psi, tl).reshape(inp.n, len(tl), L); yg = observables(pT, psi, tg)
    if sigma > 0: yl = yl + sigma * rng.standard_normal(yl.shape); yg = yg + sigma * rng.standard_normal(yg.shape)
    return inp, hT, yl, yg

# ------------------------------------------------------------------ experiments
def cmd_demo(a):
    rng = np.random.default_rng(a.seed); ps = preset(a.L)
    inp, hT, yl, yg = make_instance(a.L, a.W[0], ps, rng); t0 = time.time()
    r = learn(yl, yg, inp, ps, rng); err = np.abs(r["h"] - hT).max()
    print(f"L={a.L} W={a.W[0]} seed={a.seed}: max|h_hat-h|={err:.2e}  g_hat={r['g']:.4f}  attempts={r['attempts']}  "
          f"accepted={r['accepted']}  success(<0.05)={err < 0.05}  time={time.time() - t0:.1f}s")
    print("true  h:", np.round(hT, 3)); print("learnt h:", np.round(r["h"], 3))

def cmd_fisher(a):
    """lambda_min of F=J^T J and the Cramer-Rao error on h (unit noise), median over instances."""
    print(f"Fisher information, L={a.L}, n={a.n_inputs}, T={a.n_times}  (median over {a.ninst} instances)")
    print(f"{'W':>5} {'tmax':>5} {'lambda_min':>11} {'CR_h':>9}"); out = []
    for W in a.W:
        rng = np.random.default_rng(a.seed)
        for tmax in a.tmax:
            lm, cr = [], []
            for _ in range(a.ninst):
                inp = Inputs(a.L, a.n_inputs, rng); hT = teacher(a.L, W, rng); p = np.r_[hT, G_TRUE]
                psi = inp.states(list(range(a.L))); ts = np.linspace(0, tmax, a.n_times + 1)[1:]; J = []
                for k in range(len(p)):
                    d = np.zeros_like(p); d[k] = 1e-5
                    J.append((observables(p + d, psi, ts) - observables(p - d, psi, ts)) / 2e-5)
                F = np.array(J) @ np.array(J).T
                lm.append(np.linalg.eigvalsh(F)[0]); cr.append(np.median(np.sqrt(np.diag(np.linalg.inv(F))[:a.L])))
            print(f"{W:5g} {tmax:5g} {np.median(lm):11.3g} {np.median(cr):9.3g}")
            out.append(dict(W=W, tmax=tmax, lambda_min=float(np.median(lm)), cr_h=float(np.median(cr))))
    save(a, f"fisher_L{a.L}.json", out)

def cmd_randstart(a):
    """Fraction of single random starts ([-8,8] fields) that reach the true fields (all |err|<0.05)."""
    print(f"Random-start success, L={a.L}, {a.ninst} instances x {a.nstart} starts")
    print(f"{'W':>5} {'tmax':>5}  success"); out = []
    for W in a.W:
        rng = np.random.default_rng(a.seed)
        for tmax in a.tmax:
            ps = dict(preset(a.L), t_max=tmax, polish_nfev=200); k = n = 0
            for _ in range(a.ninst):
                inp, hT, yl, yg = make_instance(a.L, W, ps, rng)
                times = np.linspace(0, tmax, ps["n_times"] + 1)[1:]; psi = inp.states(list(range(a.L)))
                for _ in range(a.nstart):
                    f = _fit(_start(a.L, rng), psi, times, yg, 200); k += np.abs(f.x[:a.L] - hT).max() < 0.05; n += 1
            print(f"{W:5g} {tmax:5g}  {fmt(int(k), n)}"); out.append(dict(W=W, tmax=tmax, k=int(k), n=n))
    save(a, f"randstart_L{a.L}.json", out)

def cmd_endtoend(a):
    """Random start (best of --nstart) vs local init + one polish vs local init + retry loop."""
    ps = preset(a.L); tol = 0.15 if a.sigma > 0 else 0.05
    print(f"End-to-end, L={a.L}, noise sigma={a.sigma}, success = all |h_i err| < {tol}, {a.ninst} instances per W")
    print(f"{'W':>4} | {'random start':>20} | {'local+polish (1st)':>20} | {'with retry':>20} | med time/inst")
    out = []
    for W in a.W:
        rng = np.random.default_rng(a.seed); ks = np.zeros(3, int); times = []; rec = []
        for _ in range(a.ninst):
            inp, hT, yl, yg = make_instance(a.L, W, ps, rng, a.sigma); t0 = time.time()
            if not a.skip_random:
                f = random_start_fit(inp, ps, yg, rng, a.nstart); ks[0] += np.abs(f.x[:a.L] - hT).max() < tol
            acc = None if a.sigma == 0 else -1.0       # noisy data: retry test not defined, single attempt
            r = learn(yl, yg, inp, ps, rng, max_attempts=None if a.sigma == 0 else 1, accept_cost=acc)
            ks[1] += np.abs(r["first"] - hT).max() < tol; ks[2] += np.abs(r["h"] - hT).max() < tol
            times.append(time.time() - t0); rec.append(dict(first_err=float(np.abs(r["first"] - hT).max()),
                      final_err=float(np.abs(r["h"] - hT).max()), attempts=r["attempts"], accepted=r["accepted"]))
        n = a.ninst; rs = "skipped" if a.skip_random else fmt(int(ks[0]), n)
        print(f"{W:4g} | {rs:>20} | {fmt(int(ks[1]), n):>20} | {fmt(int(ks[2]), n):>20} | {np.median(times):6.1f}s")
        out.append(dict(W=W, n=n, random=int(ks[0]), first=int(ks[1]), retry=int(ks[2]), instances=rec))
    if a.sigma > 0: print("(with noise there is a single attempt, so 'with retry' equals the first attempt)")
    save(a, f"endtoend_L{a.L}_sigma{a.sigma}.json", out)

def cmd_all(a):
    q = a.quick; print("=== 1/4 Fisher information ===")
    a.L, a.W, a.tmax, a.n_inputs, a.n_times, a.ninst = 6, [0.5, 8], [2, 5, 10], 16, 8, 2 if q else 10; cmd_fisher(a)
    print("=== 2/4 Random-start fitting ===")
    a.W, a.tmax, a.ninst, a.nstart = [0.5, 4], [2, 5], 2 if q else 6, 10 if q else 20; cmd_randstart(a)
    print("=== 3/4 End-to-end, L=8 ===")
    a.L, a.W, a.ninst, a.nstart, a.sigma, a.skip_random = 8, [4, 8], 2 if q else 8, 6, 0.0, False; cmd_endtoend(a)
    print("=== 4/4 Noise test, L=8, sigma=0.01 ===")
    a.sigma, a.skip_random = 0.01, True; cmd_endtoend(a)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["demo", "fisher", "randstart", "endtoend", "all"])
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--W", type=float, nargs="+", default=[4.0, 8.0])
    ap.add_argument("--tmax", type=float, nargs="+", default=[2, 5, 10]); ap.add_argument("--ninst", type=int, default=6)
    ap.add_argument("--nstart", type=int, default=6); ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--n-inputs", dest="n_inputs", type=int, default=16); ap.add_argument("--n-times", dest="n_times", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="out")
    ap.add_argument("--skip-random", action="store_true"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); {"demo": cmd_demo, "fisher": cmd_fisher, "randstart": cmd_randstart,
                          "endtoend": cmd_endtoend, "all": cmd_all}[a.cmd](a)

if __name__ == "__main__":
    main()
