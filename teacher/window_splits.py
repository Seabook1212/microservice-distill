"""Reproduce the legacy Eadro window shuffle and audit shared observations."""

from bisect import bisect_left

import numpy as np


def upstream_split(windows, seed, test_ratio):
    """Shuffle retained windows and reserve validation within the training pool."""
    if not 0 < test_ratio < 1:
        raise ValueError('test_ratio must be between 0 and 1')
    size = sum(map(len, windows.values()))
    indices = np.arange(size)
    np.random.RandomState(seed).shuffle(indices)
    pool, test = int((1 - test_ratio) * size), int(test_ratio * size)
    val = max(1, int(pool * .1))
    if pool <= val or not test:
        raise ValueError('Too few windows for the random split; increase --limit-per-group')
    split = {i: ('train' if j < pool - val else 'val' if j < pool else 'test')
             for j, i in enumerate(indices[:pool + test])}
    offset = 0
    for run, group in windows.items():
        windows[run] = [dict(row, split=split[i]) for i, row in enumerate(group, offset) if i in split]
        offset += len(group)
    return size - pool - test


def train_intervals(rows):
    """Union of training windows, so repeated timestamps are fit just once."""
    merged = []
    for row in rows:
        if row['split'] != 'train':
            continue
        lo, hi = row['start'], row['end']
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def audit_split(windows, include_validation=False):
    events = {split: set() for split in ('train', 'val', 'test')}
    overlapping = 0
    for rows in windows.values():
        spans = train_intervals(rows)
        starts = [lo for lo, _ in spans]
        for row in rows:
            split = row['split']
            events[split].update(row['event_ids'])
            if split == 'test':
                i = bisect_left(starts, row['end']) - 1
                overlapping += int(i >= 0 and spans[i][1] > row['start'])
    report = dict(test_windows_overlapping_train=overlapping,
                  test_events_shared_with_train=len(events['test'] & events['train']))
    if include_validation:
        report.update(validation_events_shared_with_train=len(events['val'] & events['train']),
                      test_events_shared_with_validation=len(events['test'] & events['val']))
    return report
