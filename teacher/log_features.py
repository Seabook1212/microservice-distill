"""Train-only Drain vocabulary and exponential Hawkes log features."""

import hashlib
import math
import re
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
from scipy.optimize import minimize


_VARIABLE = re.compile(
    r"(?:https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]+|\b[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}\b"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b|\b0x[0-9a-fA-F]+\b"
    r"|\b[0-9a-fA-F]{16,}\b|\b\d+(?:\.\d+)?\b|(?<=[=:])[^\s,;]+)"
)


def log_tokens(line, app):
    if app == 'TT':
        # Strip Spring Boot timestamp, process, thread, and logger prefix.
        body = re.split(r'\]\s+[^:]+:\s+', line[23:], maxsplit=1)[-1]
    else:
        body = line.split(']', 1)[-1]
        body = re.sub(r'\(([^:()]+):\d+:([^()]+)\)', r'(\1:\2)', body)
    body = re.sub(r'(LOGIN USER\s*:).*', r'\1 <*>', body, flags=re.I)
    body = re.sub(r'\b(User|username|password|token)\s+[^\s,;]+', r'\1 <*>', body, flags=re.I)
    body = _VARIABLE.sub(' <*> ', body)
    # Bound the work on unusually long lines. Persist hashes, rather than raw template text.
    return tuple('*' if word == '<*>' else hashlib.sha256(word.encode()).hexdigest()[:16]
                 for word in body.lower().split()[:96])


class Drain:
    """Fixed-depth length/prefix tree, token similarity and wildcard generalization."""

    def __init__(self, similarity=0.5, depth=2):
        self.similarity = similarity
        self.depth = depth
        self.root = {}
        self.templates = []

    def leaf(self, tokens, create=False):
        # Index paths by immutable original tokens; wildcard tokens route to the wildcard child.
        node = self.root
        for key in (len(tokens), *tokens[:self.depth]):
            if create:
                node = node.setdefault(key, {})
            elif key in node:
                node = node[key]
            else:
                return ()
        return node.setdefault('ids', []) if create else node.get('ids', ())

    def match(self, tokens, training=False):
        best = (-1, -1)
        chosen = None
        for index in self.leaf(tokens):
            template = self.templates[index]
            equal = sum(a == b and a != '*' for a, b in zip(template, tokens))
            wildcards = template.count('*')
            if not training and equal + wildcards != len(tokens):
                continue
            score = (equal, wildcards)
            if score > best:
                chosen, best = index, score
        if training and (chosen is None or best[0] < self.similarity * len(tokens)):
            chosen = len(self.templates)
            self.leaf(tokens, create=True).append(chosen)
            self.templates.append(tokens)
        elif training:
            self.templates[chosen] = tuple(a if a == b else '*'
                                           for a, b in zip(self.templates[chosen], tokens))
        return chosen


class LogFeatures:
    def __init__(self, max_templates=16, decay=3.0):
        if max_templates < 1 or decay <= 0 or not math.isfinite(decay):
            raise ValueError('log_max_templates and log_hawkes_decay must be positive')
        self.max_templates, self.decay = max_templates, decay
        self.drain = Drain()

    @property
    def names(self):
        return ['log_hawkes_unknown'] + [f'log_hawkes_template_{i}' for i in range(1, self.size)]

    def category(self, tokens):
        return self.vocabulary.get(self.drain.match(tokens), 0)

    def fit(self, sequences):
        """Each callback pass streams (lo, hi, log rows) from training intervals only."""
        for _, _, rows in sequences():
            for _, _, tokens in rows:
                if tokens:
                    self.drain.match(tokens, training=True)
        counts = Counter(self.drain.match(tokens) for _, _, rows in sequences()
                         for _, _, tokens in rows)
        indices = sorted((i for i in counts if i is not None), key=lambda i: (-counts[i], i))
        indices = indices[:self.max_templates]
        self.vocabulary = {index: channel for channel, index in enumerate(indices, 1)}
        self.size = len(indices) + 1
        self.counts = [sum(n for i, n in counts.items() if i not in self.vocabulary)]
        self.counts += [counts[i] for i in indices]
        if not indices:
            raise ValueError('No Drain templates in retained training log intervals')

        rows_by_target = defaultdict(list)
        exposure = np.zeros(self.size)
        duration = 0.0
        for lo, hi, rows in sequences():
            if not rows:
                continue
            duration += hi - lo
            history = np.zeros(self.size)
            last = lo
            for ts, group in groupby(rows, key=lambda row: row[0]):
                history *= np.exp(-self.decay * (ts - last))
                categories = Counter(self.category(tokens) for _, _, tokens in group)
                for cat, multiplicity in categories.items():
                    rows_by_target[cat].append((history.copy(), multiplicity))
                for cat, multiplicity in categories.items():
                    history[cat] += self.decay * multiplicity
                    exposure[cat] += multiplicity * -np.expm1(-self.decay * (hi - ts))
                last = ts
        self.baseline = np.full(self.size, 1e-6)
        self.excitation = np.eye(self.size) * .05
        integrals = np.r_[duration, exposure + 1.0]  # Unit L1 penalty on excitation.
        for target, observations in rows_by_target.items():
            history, multiplicity = zip(*observations)
            design = np.column_stack((np.ones(len(history)), np.asarray(history)))
            weight = np.asarray(multiplicity)
            count = weight.sum()
            # Scale by integrated exposure because frequent and rare templates can
            # differ by orders of magnitude in the same fit.
            scale = integrals / count
            design /= scale
            weight = weight / count

            def objective(params):
                intensity = np.einsum('ij,j->i', design, params)
                loss = params.sum() - weight @ np.log(intensity)
                grad = 1 - np.einsum('i,ij->j', weight / intensity, design)
                return loss, grad

            start = np.r_[max(1e-6, count / duration), self.excitation[target]] * scale
            fit = minimize(objective, start, jac=True, method='L-BFGS-B',
                           bounds=[(1e-6 * scale[0], None)] + [(0., s) for s in scale[1:]],
                           options={'maxiter': 500, 'ftol': 1e-8})
            if not fit.success or not np.isfinite(fit.fun):
                raise RuntimeError(f'Hawkes fitting failed for channel {target}: {fit.message}')
            self.baseline[target], self.excitation[target] = fit.x[0] / scale[0], fit.x[1:] / scale[1:]

    def intensities(self, start, boundaries, events):
        """Post-event intensity at each slice end, with history reset at the window start."""
        times = np.fromiter((row[0] for row in events), dtype=float)
        categories = np.fromiter((row[2] for row in events), dtype=int)
        usable = (boundaries[:, None] >= times) & (times > start)
        lag = np.maximum(boundaries[:, None] - times, 0)
        weights = self.decay * np.exp(-self.decay * lag) * usable
        history = np.zeros((len(boundaries), self.size))
        np.add.at(history.T, categories, weights.T)
        return self.baseline + history @ self.excitation.T, usable.any(axis=1)

    def metadata(self):
        return dict(method='drain_exponential_hawkes', decay=self.decay, train_counts=self.counts,
                    templates=[list(self.drain.templates[i]) for i in self.vocabulary],
                    baseline=self.baseline.tolist(), excitation=self.excitation.tolist())
