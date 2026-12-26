"""Development-only single-attack wrist prediction; no APF accuracy claim."""
import numpy as np


def bem_delta(p0, p1, f0, f1, left):
    """Signed mocap-axis displacement proxy, assuming 11.79 mm/unit."""
    def x(p):
        return 14 * (p // 12) + (0,1,2,3,4,6,7,8,9,10,11,12)[p % 12]
    if left:
        p0, p1 = 124-p0, 124-p1
    return (1 if left else -1) * 11.79 * (x(p1)-x(p0)-2*(f1-f0))


def features(p0, p1, f0, f1, left, dt):
    dp = p1-p0
    df = (f1-f0)*(-1 if left else 1)
    return (dp, df, dp*dt, df*dt)


def huber_fit(x, y, delta=10., iterations=100):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(delta) or delta <= 0 or iterations < 1:
        raise ValueError('invalid regression input')
    w = np.ones(len(y))
    for _ in range(iterations):
        beta = np.linalg.lstsq(x*np.sqrt(w[:,None]), y*np.sqrt(w), rcond=None)[0]
        w = np.minimum(1., delta/np.maximum(abs(y-x@beta), 1e-12))
    return beta


def evaluate(x, y, bem, groups):
    x, y, bem, groups = map(np.asarray, (x,y,bem,groups))
    if y.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all() or len(np.unique(groups)) < 2 or x.shape != (len(y),4) or bem.shape != y.shape or groups.shape != y.shape or not np.isfinite(bem).all():
        raise ValueError('invalid holdout input')
    result = {}
    for mode in ('zero','bem_fixed','bem_scale','huber'):
        pred = np.zeros(len(y)); folds = []
        for group in np.unique(groups):
            te = groups == group; tr = ~te
            if mode == 'bem_fixed': pred[te] = bem[te]
            if mode == 'bem_scale':
                den = bem[tr]@bem[tr]
                pred[te] = bem[te]*max(0., (bem[tr]@y[tr])/den) if den else 0.
            if mode == 'huber': pred[te] = x[te]@huber_fit(x[tr],y[tr])
            folds.append(float(np.mean(abs(y[te]-pred[te]))))
        result[mode] = dict(mae=float(np.mean(abs(y-pred))), rmse=float(np.sqrt(np.mean((y-pred)**2))), macro_mae=float(np.mean(folds)), folds=folds)
    return result


def load_trials(root):
    """Local development data only. Preserve missing attacks as barriers."""
    from pathlib import Path
    import pandas as pd
    rows = []
    for d in sorted(Path(root).iterdir()):
        if not (d/'motion_hand_imputed.csv').is_file():
            continue
        f = pd.read_csv(d/'fingering_events.csv')
        m = pd.read_csv(d/'motion_hand_imputed.csv')
        t = pd.read_csv(d/'kinematics.csv').time_sec.to_numpy()
        if not len(t) or len(t) != len(m) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError('invalid motion timeline')
        f['side'] = f.hand.fillna(f.finger_name.str[0])
        unknown = f[~f.side.isin(['L','R'])].onset.to_numpy()
        for h,g in f.groupby('side'):
            if h not in ('L','R'): continue
            w = m[h+'Wrist_x'].to_numpy()
            groups = list(g.groupby('onset'))
            for (a,u),(b,v) in zip(groups,groups[1:]):
                if not .067 <= b-a <= 1 or len(u)!=1 or len(v)!=1 or np.any((unknown>=a)&(unknown<=b)):
                    continue
                r,s = u.iloc[0],v.iloc[0]
                if r.hand!=h or s.hand!=h or r.finger not in range(1,6) or s.finger not in range(1,6): continue
                if a<t[0] or b>t[-1]: continue
                i,j = [np.argmin(abs(t-z)) for z in (a,b)]
                if not np.isfinite([w[i],w[j]]).all(): continue
                args = (int(r.pitch),int(s.pitch),int(r.finger),int(s.finger),h=='L')
                rows.append((features(*args,b-a),w[j]-w[i],bem_delta(*args),d.name.split('_T2')[0]))
    if not rows: raise ValueError('no eligible transitions')
    return tuple(np.asarray(a) for a in zip(*rows))


if __name__ == '__main__':
    import argparse, json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    args = parser.parse_args()
    x,y,bem,groups = load_trials(args.root)
    print(json.dumps(dict(transitions=len(y), directory_groups=len(np.unique(groups)), coordinate_units="native mocap units; mm assumption unverified", fold_counts=[int((groups==g).sum()) for g in np.unique(groups)], metrics=evaluate(x,y,bem,groups)), indent=2))
