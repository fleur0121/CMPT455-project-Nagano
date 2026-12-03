#!/usr/bin/env python3
"""Compare archived and current result CSVs without running experiments.

Defaults exclude verification_*.csv, preprocessing_environment_check.csv,
lof_baseline_checks.csv, and iforest_baseline_checks.csv. Timing columns,
time-ratio report metrics, ratio_status, ratios_below_1, ratios_above_1,
ratios_equal_1, and fit/predict_difference_pct_vs_repeat1 are excluded.
All remaining numeric values use absolute tolerance 1e-9 (relative tolerance 0);
NaNs compare equal and other strings compare exactly. Missing files fail final
checks. Use --allow-missing only for incremental checks between notebooks.
"""

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import fnmatch
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TOLERANCE = Decimal('1e-9')
NON_FAILURE_STATUSES = {'matched', 'allowed_missing_file'}
REPORT_COLUMNS = ['filename', 'key', 'column', 'old', 'new', 'status']
IDENTIFIERS = (
    'section', 'item', 'model', 'condition', 'metric', 'source', 'method',
    'N', 'random_state', 'k', 'fold', 'candidate', 'setting', 'context',
    'attempt', 'phase', 'group', 'feature', 'component', 'cluster',
    'row_index', 'kmeans_cluster', 'fold_a', 'fold_b', 'contamination',
)


def equal(old, new):
    """Compare numeric cells with absolute tolerance and other cells exactly."""
    if pd.isna(old) or pd.isna(new):
        return bool(pd.isna(old) and pd.isna(new))
    if old == new:
        return True
    try:
        left, right = Decimal(old), Decimal(new)
        if left.is_nan() or right.is_nan():
            return left.is_nan() and right.is_nan()
        if left.is_infinite() or right.is_infinite():
            return left == right
        return abs(left - right) <= TOLERANCE
    except InvalidOperation:
        return False


def time_field(name, derived=True, metric=False):
    name = str(name).lower()
    basic = ('seconds' in name or name.startswith('total_ratio')
             or name.startswith('mi_over_fit_predict_ratio')
             or name.startswith('relative_') or (metric and 'ratio' in name))
    extra = (name in {'ratio_status', 'ratios_below_1', 'ratios_above_1',
                      'ratios_equal_1'}
             or name in {'fit_difference_pct_vs_repeat1',
                            'predict_difference_pct_vs_repeat1'})
    return derived if extra else basic


def read_csv(path, derived=True):
    # Read text first so mixed numeric/text report values retain their precision.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False,
                        na_values=['', 'NaN', 'nan'])
    frame = frame.drop(columns=[c for c in frame if time_field(c, derived)])
    if path.name.startswith('report_numbers') and 'metric' in frame:
        frame = frame.loc[~frame['metric'].map(
            lambda value: time_field(value, derived, metric=True))]
    return frame.reset_index(drop=True)


def key_token(value):
    if pd.isna(value):
        return ('missing', '')
    try:
        number = Decimal(value)
        if number.is_finite():
            return ('number', number)
    except InvalidOperation:
        pass
    return ('text', value)


def compare_frames(filename, old, new, emit):
    """Align identifiers; match duplicate rows before pairing remaining rows."""
    common = [c for c in old if c in new]
    for column in old.columns.difference(new.columns):
        emit(filename, '', column, 'present', '', 'missing_column')
    for column in new.columns.difference(old.columns):
        emit(filename, '', column, '', 'present', 'added_column')
    keys = [c for c in IDENTIFIERS if c in common]

    def groups(frame):
        result = defaultdict(list)
        for index, row in frame.iterrows():
            token = tuple(key_token(row[c]) for c in keys) if keys else ()
            result[token].append(index)
        return result

    before, after = groups(old), groups(new)
    for token in dict.fromkeys([*before, *after]):
        left, right = before.get(token, []), after.get(token, [])
        representative = old.loc[left[0]] if left else new.loc[right[0]]
        label = {c: None if pd.isna(representative[c]) else representative[c]
                 for c in keys}
        # Maximum matching avoids greedy ambiguity near the tolerance boundary.
        matches = {}

        def augment(i, seen):
            for j in right:
                if j in seen or not all(equal(old.at[i, c], new.at[j, c])
                                        for c in common):
                    continue
                seen.add(j)
                if j not in matches or augment(matches[j], seen):
                    matches[j] = i
                    return True
            return False

        # Unique keys are paired directly; duplicate groups need value matching.
        if len(left) > 1 or len(right) > 1:
            for i in left:
                augment(i, set())
        unmatched_left = [i for i in left if i not in matches.values()]
        unmatched_right = [j for j in right if j not in matches]
        for position in range(max(len(unmatched_left), len(unmatched_right))):
            i = unmatched_left[position] if position < len(unmatched_left) else None
            j = unmatched_right[position] if position < len(unmatched_right) else None
            key = json.dumps(dict(label, baseline_row=i, current_row=j),
                             ensure_ascii=False, sort_keys=True)
            if i is None or j is None:
                frame, index = (new, j) if i is None else (old, i)
                for c in frame.columns:
                    emit(filename, key, c, '' if i is None else old.at[i, c],
                         '' if j is None else new.at[j, c],
                         'added_row' if i is None else 'missing_row')
                if not len(frame.columns):
                    emit(filename, key, '', '', '',
                         'added_row' if i is None else 'missing_row')
            else:
                for c in common:
                    if not equal(old.at[i, c], new.at[j, c]):
                        emit(filename, key, c, old.at[i, c], new.at[j, c],
                             'different')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path,
                        default=ROOT / 'archive/results/final_outputs_before_refactor/results')
    parser.add_argument('--current', type=Path,
                        default=ROOT / 'final_submission/outputs/results')
    parser.add_argument('--report', type=Path,
                        default=ROOT / 'archive/results/refactor_comparison.csv')
    parser.add_argument('--files', nargs='+', help='CSV names, globs, or prefixes; comma-separated lists also accepted')
    parser.add_argument('--exclude-baseline-checks', action='store_true', default=True,
                        help='Exclude the two approved baseline-check files (default)')
    parser.add_argument('--exclude-time-derived', action='store_true', default=True,
                        help='Exclude approved time-derived fields (default)')
    parser.add_argument('--allow-missing', action='store_true',
                        help='Incremental checks only: report absent current files without failing; added files still fail')
    parser.add_argument('--stop-on-first-difference', action='store_true',
                        help='Stop after saving all diagnostics for the first differing file')
    args = parser.parse_args(argv)
    for path in (args.baseline, args.current):
        if not path.is_dir():
            parser.error(f'CSV directory does not exist: {path}')
    report = args.report.resolve()
    if any(report.parent == directory.resolve() for directory in
           (args.baseline, args.current)):
        parser.error('Report must be outside the input directories')
    files = {}
    for directory in (args.baseline, args.current):
        files[directory] = {p.name: p for p in directory.glob('*.csv')
                            if p.resolve() != report}
    patterns = [part for item in (args.files or []) for part in item.split(',') if part]

    def selected(name):
        if fnmatch.fnmatchcase(name, 'verification_*.csv') or name == 'preprocessing_environment_check.csv':
            return False
        if args.exclude_baseline_checks and name in {
                'lof_baseline_checks.csv', 'iforest_baseline_checks.csv'}:
            return False
        return not patterns or any(fnmatch.fnmatchcase(name, p) or name.startswith(p)
                                   for p in patterns)

    names = sorted(n for n in files[args.baseline].keys() | files[args.current].keys()
                   if selected(n))
    if not names:
        parser.error('No CSV files matched the selection')
    if any(report == p.resolve() for directory in files.values() for p in directory.values()):
        parser.error('Report must not overwrite an input CSV')
    diffs = []

    def emit(*values):
        diffs.append(dict(zip(REPORT_COLUMNS, values)))

    checked = 0
    for name in names:
        start = len(diffs)
        old_path, new_path = files[args.baseline].get(name), files[args.current].get(name)
        if old_path is None or new_path is None:
            emit(name, '', '', 'present' if old_path else '',
                 'present' if new_path else '',
                 ('allowed_missing_file' if args.allow_missing else 'missing_file')
                 if new_path is None else 'added_file')
        else:
            frames = []
            for side, path in [('baseline', old_path), ('current', new_path)]:
                try:
                    frames.append(read_csv(path, args.exclude_time_derived))
                except (OSError, ValueError, pd.errors.ParserError) as error:
                    emit(name, side, '', '', str(error), 'read_error')
            if len(frames) == 2:
                compare_frames(name, *frames, emit)
                if len(diffs) == start:
                    emit(name, json.dumps({'rows': len(frames[0])}),
                         f'{len(frames[0].columns)} columns', '', '', 'matched')
        checked += 1
        if args.stop_on_first_difference and any(
                row['status'] not in NON_FAILURE_STATUSES for row in diffs[start:]):
            break
    args.report.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diffs, columns=REPORT_COLUMNS).to_csv(args.report, index=False)
    failures = sum(row['status'] not in NON_FAILURE_STATUSES for row in diffs)
    print(f'Compared {checked}/{len(names)} files; mismatch count: {failures}; '
          f'{len(diffs)} report rows; report: {args.report}')
    if args.allow_missing:
        print('Incremental check: missing current files allowed; rerun without '
              '--allow-missing for final validation')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
