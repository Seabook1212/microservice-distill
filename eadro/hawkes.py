"""Per-service, per-window exponential Hawkes baseline estimation."""

from itertools import groupby

import numpy as np
from scipy.optimize import minimize


def backend_for(name):
    if name == 'scipy':
        return likelihood_baseline
    if name != 'tick':
        raise ValueError(f'Unknown Hawkes backend: {name}')
    try:
        from tick.hawkes import HawkesADM4
    except (ImportError, OSError) as exc:
        raise RuntimeError('The tick backend needs a working tick.hawkes.HawkesADM4. '
                           'Use --hawkes-backend scipy for the portable likelihood fit.') from exc

    def adm4(times, marks, width, duration):
        knots = []
        for i in range(width):
            values = times[marks == i]
            if len(values):
                # Separate tied events without exceeding the observation interval.
                step = min(1e-5, duration / (2 * len(values)))
                values = np.minimum(values, duration - step * (len(values) - 1))
                values = values + step * np.arange(len(values))
            else:
                values = np.array([0.0])
            knots.append(values)
        model = HawkesADM4(3.0)
        model.fit(knots, end_times=duration, baseline_start=np.full(width, .2))
        return np.asarray(model.baseline)

    return adm4


def likelihood_baseline(times, marks, width, duration):
    """Fit finite-window likelihood with decay 3 and L1-penalized excitation."""
    baseline = np.zeros(width)
    if len(times) == 0:
        return baseline

    active, local = np.unique(marks, return_inverse=True)
    decay = 3.0
    history = np.zeros(len(active))
    design = np.empty((len(times), len(active)))
    last = 0.0
    for ts, group in groupby(range(len(times)), key=times.__getitem__):
        indices = list(group)
        history *= np.exp(-decay * (ts - last))
        design[indices] = history
        np.add.at(history, local[indices], decay)
        last = ts
    exposure = np.bincount(local, weights=-np.expm1(-decay * (duration - times)),
                           minlength=len(active)) + 1.0
    for i, event in enumerate(active):
        samples = design[local == i]
        count = len(samples)
        # Normalize the parameters so the integrated intensity has unit gradient.
        scale = np.r_[duration, exposure] / count
        x = np.column_stack((np.ones(count), samples)) / scale
        if np.all(x[:, 1:].mean(0) <= x[0, 0]):
            baseline[event] = count / duration
            continue

        def objective(params):
            intensity = np.einsum('ij,j->i', x, params)
            return params.sum() - np.log(intensity).mean(), 1 - (x / intensity[:, None]).mean(0)

        start = np.zeros(len(active) + 1)
        start[0] = 1
        fit = minimize(objective, start, jac=True, method='L-BFGS-B',
                       bounds=[(1e-8 * scale[0], None)] + [(0, a) for a in scale[1:]],
                       options={'maxiter': 500, 'ftol': 1e-8})
        if not fit.success or not np.isfinite(fit.fun):
            raise RuntimeError(f'Window Hawkes fit failed for channel {event}: {fit.message}')
        baseline[event] = fit.x[0] / scale[0]
    return baseline
