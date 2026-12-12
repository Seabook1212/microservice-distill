"""ART's channel cut tree over historical failure representations."""

from collections import Counter

import numpy as np


def _merge_candidates(node):
    if 'children' not in node:
        return
    left, right = node['children']
    if 'children' not in left and 'children' not in right:
        yield node
    yield from _merge_candidates(left)
    yield from _merge_candidates(right)


def fit_tree(representations, labels, max_clusters=25):
    if not labels:
        return None
    vectors = np.asarray(representations, dtype=np.float64)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)

    def leaf(indices):
        counts = Counter(labels[i] for i in indices)
        average = unit[indices].mean(0)
        return dict(fault_type=min(counts, key=lambda name: (-counts[name], name)),
                    distance=float(1 - average @ average))

    indices = np.arange(len(labels))
    root = leaf(indices)
    pending = [(root, indices, 0)]
    available = np.ones(vectors.shape[1], dtype=bool)
    n_leaves = 1
    while pending and available.any():
        gains = np.stack([vectors[ids].var(axis=0) for _, ids, _ in pending])
        gains[:, ~available] = 0
        index, channel = np.unravel_index(gains.argmax(), gains.shape)
        if gains[index, channel] <= 0:
            break
        node, ids, depth = pending.pop(index)
        values = vectors[ids, channel]

        def separation(cut):
            left = values <= cut
            return -(unit[ids[left]].mean(0) @ unit[ids[~left]].mean(0))

        cutoff = max(np.unique(values)[:-1], key=separation)
        left = values <= cutoff
        parts = [ids[left], ids[~left]]
        children = [leaf(part) for part in parts]
        node.update(channel=int(channel), cutoff=float(cutoff), children=children)
        available[channel] = False
        n_leaves += 1
        if depth + 1 < 50:
            pending.extend((child, part, depth + 1)
                           for child, part in zip(children, parts, strict=True) if len(part) > 1)
    while n_leaves > max_clusters:
        node = min(_merge_candidates(root), key=lambda item: item['distance'])
        for key in ('channel', 'cutoff', 'children'):
            del node[key]
        n_leaves -= 1
    return root


def predict_type(tree, sld):
    if tree is None:
        return None, []
    channels = []
    while 'children' in tree:
        channel = tree['channel']
        channels.append(channel)
        tree = tree['children'][int(sld[channel] > tree['cutoff'])]
    return tree['fault_type'], channels
