#!/usr/bin/env python3
"""Plot serving benchmark sweeps. Requires matplotlib and PyYAML.

    python analyze.py results/<experiment> [results/<other-experiment>]

Writes runs.csv, aggregate.csv and per-workload plots (Pareto frontier, latency CDFs).
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/better-afd-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

LATENCIES = {
    'ttft_ms': 'TTFT (ms)',
    'tpot_ms': 'TPOT (ms/token)',
    'e2e_latency_ms': 'End-to-end latency (ms)',
    'inter_chunk_latency_ms': 'Inter-chunk gap (ms)',
}
STATS = ('mean', 'p50', 'p95', 'p99')


def read_json(path):
    return json.loads(path.read_text())


def load_cases(directories, labels):
    """Read summarized case directories, including failed and aborted runs."""
    cases = []
    seen = set()
    for directory, label in zip(directories, labels):
        paths = sorted(p for p in directory.iterdir()
                       if p.is_dir() and (p / 'config.yaml').exists() and p.name != 'server')
        if not paths:
            raise ValueError(f'{directory}: no benchmark case directories')
        for path in paths:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            config = yaml.safe_load((path / 'config.yaml').read_text())
            metadata = read_json(path / 'metadata.json')
            if metadata.get('pilot'):
                continue
            summary = read_json(path / 'summary.json')
            expected = summary.get('expected_requests', config.get('num_requests',
                                   summary['completed_requests'] + summary['failed_requests']))
            missing = expected - summary['completed_requests'] - summary['failed_requests']
            if expected <= 0 or missing < 0:
                raise ValueError(f'{path}: inconsistent request counts')
            with (path / 'request_results.jsonl').open() as handle:
                requests = [json.loads(line) for line in handle if line.strip()]
            workload = config['selected_workload']
            # Separate panels for different workloads or measurement protocols.
            protocol = {k: config.get(k) for k in (
                'model', 'precision', 'total_gpus', 'seed', 'num_requests',
                'warmup_requests', 'dataset', 'arrival_distribution', 'sampling',
                'request_timeout_s', 'tokenizer', 'tokenizer_revision')}
            protocol['workload'] = workload
            # Each teammate's tokenizer lives under their own scratch folder; the same
            # model with a different path is the same protocol.
            if protocol['tokenizer']:
                protocol['tokenizer'] = Path(protocol['tokenizer']).name
            key = json.dumps(protocol, sort_keys=True)
            row = dict(experiment=label, source=str(path.resolve()),
                       workload=workload['name'], input_len=workload['input_len'],
                       output_len=workload['output_len'], model=config['model'],
                       precision=config['precision'], total_gpus=config['total_gpus'],
                       request_rate=float(config['selected_request_rate']),
                       repeat=config['selected_repeat'],
                       status=summary['status'], expected_requests=expected,
                       missing_requests=missing,
                       success_rate_pct=100 * summary['completed_requests'] / expected,
                       measurement_duration_s=summary['measurement_duration_s'],
                       completed_requests=summary['completed_requests'],
                       failed_requests=summary['failed_requests'],
                       completed_requests_per_s=summary['completed_requests_per_s'],
                       output_tokens_per_s=summary['output_tokens_per_s'])
            for metric in (*LATENCIES, 'client_dispatch_lag_ms'):
                for stat in STATS:
                    row[f'{metric}_{stat}'] = summary[metric][stat]
            cases.append(dict(key=key, row=row, path=path, protocol=protocol, requests=requests))
            if row['status'] != 'complete' or row['failed_requests'] or missing:
                print(f"Warning: {path.name}: {row['completed_requests']}/{expected} successful, "
                      f"{row['failed_requests']} failed, {missing} missing ({row['status']})",
                      file=sys.stderr)
    if not cases:
        raise ValueError('No non-pilot cases found')
    return cases


def aggregate(cases):
    """Median of per-run metrics, with min/max repeat ranges (not a CI)."""
    groups = {}
    for case in cases:
        row = case['row']
        groups.setdefault((case['key'], row['experiment'], row['request_rate']), []).append(row)
    points = []
    metrics = ['completed_requests_per_s', 'output_tokens_per_s'] + [
        f'{metric}_{stat}' for metric in (*LATENCIES, 'client_dispatch_lag_ms') for stat in STATS]
    for (key, label, rate), rows in groups.items():
        if len({row['repeat'] for row in rows}) != len(rows):
            raise ValueError(f'{label}, rate {rate}: duplicate repeats in the same measurement group')
        point = dict(key=key, experiment=label, request_rate=rate, repeats=len(rows),
                     statuses=','.join(sorted({r['status'] for r in rows})))
        for count in ('expected_requests', 'completed_requests', 'failed_requests', 'missing_requests'):
            point[count] = sum(r[count] for r in rows)
        point['success_rate_pct'] = 100 * point['completed_requests'] / point['expected_requests']
        point['all_successful'] = (all(r['status'] == 'complete' for r in rows)
                                   and point['completed_requests'] == point['expected_requests'])
        for metric in metrics:
            values = [r[metric] for r in rows if r[metric] is not None]
            point[metric] = statistics.median(values) if values else None
            point[metric + '_min'] = min(values) if values else None
            point[metric + '_max'] = max(values) if values else None
        points.append(point)
    return points


def frontier(points, latency):
    """Maximize throughput and minimize latency; keep ties as nondominated."""
    valid = [p for p in points if p[latency] is not None and p['all_successful']]
    return sorted([p for p in valid if not any(
        q['output_tokens_per_s'] >= p['output_tokens_per_s'] and q[latency] <= p[latency]
        and (q['output_tokens_per_s'] > p['output_tokens_per_s'] or q[latency] < p[latency])
        for q in valid)], key=lambda p: p['output_tokens_per_s'])


def write_csv(path, rows, fieldnames=None):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, directory, stem, title, formats):
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    for fmt in formats:
        path = directory / f'{stem}.{fmt}'
        fig.savefig(path, dpi=180)
        print(f'Wrote {path}')
    plt.close(fig)


def decorate(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.25)
    if ax.lines or ax.collections:
        ax.legend(fontsize=8)


def mark_failures(ax, rows, x_key, y_key):
    failed = [p for p in rows if not p['all_successful']]
    if failed:
        ax.scatter([p[x_key] for p in failed], [p[y_key] for p in failed],
                   marker='x', s=85, color='crimson', zorder=5,
                   label='Failed/incomplete run(s)' if not any(
                       name == 'Failed/incomplete run(s)' for name in ax.get_legend_handles_labels()[1]) else None)



def plot_group(directory, cases, points, labels, stat, formats):
    protocol = cases[0]['protocol']
    workload = protocol['workload']
    title = (f"{workload['name']}: {workload['input_len']} input / {workload['output_len']} output tokens"
             f" | {protocol['total_gpus']} GPUs | {protocol['model']} ({protocol['precision']})")
    colors = {label: plt.get_cmap('tab10')(i % 10) for i, label in enumerate(labels)}
    metrics = [('completed_requests_per_s', 'Completed requests/s'),
               ('output_tokens_per_s', 'Output tokens/s')] + [
                   (f'{key}_{stat}', f'{stat.upper()} {name}') for key, name in LATENCIES.items()]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        for label in labels:
            rows = sorted((p for p in points if p['experiment'] == label and p[metric] is not None),
                          key=lambda p: p['request_rate'])
            if not rows:
                continue
            x, y = [p['request_rate'] for p in rows], [p[metric] for p in rows]
            ax.plot(x, y, 'o-', color=colors[label], label=label)
            ax.fill_between(x, [p[metric + '_min'] for p in rows],
                            [p[metric + '_max'] for p in rows], color=colors[label], alpha=.15)
            mark_failures(ax, rows, 'request_rate', metric)
        decorate(ax, 'Offered load (requests/s)', ylabel)
    save(fig, directory, 'load_curves',
         title + '\nLatency: successful requests only; median across repeats; shading: min–max', formats)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label in labels:
        rows = sorted((p for p in points if p['experiment'] == label), key=lambda p: p['request_rate'])
        ax.plot([p['request_rate'] for p in rows], [p['success_rate_pct'] for p in rows],
                'o-', color=colors[label], label=label)
        mark_failures(ax, rows, 'request_rate', 'success_rate_pct')
        for p in rows:
            if not p['all_successful']:
                ax.annotate(f"{p['completed_requests']}/{p['expected_requests']} successful\n"
                            f"{p['failed_requests']} failed, {p['missing_requests']} missing",
                            (p['request_rate'], p['success_rate_pct']), xytext=(-8, -32),
                            textcoords='offset points', ha='right', fontsize=8)
    decorate(ax, 'Offered load (requests/s)', 'Successful requests (% of expected)')
    ax.set_ylim(-5, 110)
    save(fig, directory, 'request_outcomes', title + '\nCounts pooled across repeats', formats)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, metric in zip(axes, ('ttft_ms', 'tpot_ms', 'e2e_latency_ms')):
        key = f'{metric}_{stat}'
        for label in labels:
            rows = sorted((p for p in points if p['experiment'] == label and p[key] is not None),
                          key=lambda p: p['request_rate'])
            ax.scatter([p['output_tokens_per_s'] for p in rows], [p[key] for p in rows],
                       color=colors[label], label=label)
            mark_failures(ax, rows, 'output_tokens_per_s', key)
            for p in rows:
                ax.annotate(f"{p['request_rate']:g}", (p['output_tokens_per_s'], p[key]),
                            xytext=(4, 4), textcoords='offset points', fontsize=8)
        best = frontier(points, key)
        ax.plot([p['output_tokens_per_s'] for p in best], [p[key] for p in best],
                'k--', alpha=.6, label='Pareto frontier (all requests successful)')
        decorate(ax, 'Output throughput (tokens/s)', f'{stat.upper()} {LATENCIES[metric]}')
    save(fig, directory, 'pareto',
         title + '\nLatency: successful requests only; point labels: offered requests/s', formats)

    # Empirical CDFs pool successful requests from repeats at the SAME offered load.
    for rate in sorted({p['request_rate'] for p in points}):
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        samples = {label: {m: [] for m in ('ttft_ms', 'tpot_ms', 'e2e_latency_ms')} for label in labels}
        for case in cases:
            row = case['row']
            if row['request_rate'] != rate:
                continue
            for request in case['requests']:
                if request['success']:
                    for metric, values in samples[row['experiment']].items():
                        value = request[metric]
                        if value is not None and math.isfinite(value):
                            values.append(value)
        outcomes = {p['experiment']: p for p in points if p['request_rate'] == rate}
        for ax, metric in zip(axes, ('ttft_ms', 'tpot_ms', 'e2e_latency_ms')):
            for label in labels:
                values = sorted(samples[label][metric])
                if values:
                    outcome = outcomes[label]
                    expected = outcome['expected_requests']
                    note = (f"{outcome['failed_requests']} failed, {outcome['missing_requests']} missing")
                    ax.step(values, [(i + 1) / expected for i in range(len(values))],
                            where='post', color=colors[label],
                            label=f'{label}: {len(values)}/{expected} measured; {note}')
            decorate(ax, LATENCIES[metric], 'Cumulative fraction of expected requests')
            ax.set_ylim(0, 1.02)
        save(fig, directory, f'cdf_r{rate:g}',
             title + f'\nOffered load: {rate:g} requests/s; successful measurements / all expected requests', formats)



def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiments', nargs='+', type=Path)
    parser.add_argument('--labels', nargs='+', help='One legend label per experiment, in input order')
    parser.add_argument('-o', '--output-dir', type=Path, help='Default: first experiment/analysis')
    parser.add_argument('--stat', choices=STATS, default='p99', help='Latency statistic for curves/frontiers (default: p99)')
    parser.add_argument('--formats', nargs='+', choices=('png', 'pdf', 'svg'), default=['png'])
    args = parser.parse_args()
    labels = args.labels or [p.resolve().name for p in args.experiments]
    if len(labels) != len(args.experiments) or len(set(labels)) != len(labels):
        parser.error('Provide one unique label per experiment')
    cases = load_cases(args.experiments, labels)
    points = aggregate(cases)
    output = args.output_dir or args.experiments[0] / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'runs.csv', [c['row'] for c in cases])
    write_csv(output / 'aggregate.csv', points)
    failure_fields = ['experiment', 'source', 'request_id', 'error', 'http_status',
                      'observed_duration_ms', 'ttft_ms']
    failures = []
    for case in cases:
        for request in case['requests']:
            if not request['success']:
                failures.append(dict(experiment=case['row']['experiment'], source=case['row']['source'],
                                     request_id=request['request_id'], error=request.get('error'),
                                     http_status=request.get('http_status'),
                                     observed_duration_ms=request.get('e2e_latency_ms'),
                                     ttft_ms=request.get('ttft_ms')))
    write_csv(output / 'request_failures.csv', failures, failure_fields)
    for key in sorted({c['key'] for c in cases}):
        selected = [c for c in cases if c['key'] == key]
        workload = selected[0]['protocol']['workload']
        slug = re.sub(r'[^A-Za-z0-9_-]+', '_', workload['name'])
        name = f"{slug}_in{workload['input_len']}_out{workload['output_len']}_{hashlib.sha256(key.encode()).hexdigest()[:8]}"
        directory = output / name
        directory.mkdir(exist_ok=True)
        (directory / 'protocol.json').write_text(json.dumps(selected[0]['protocol'], indent=2) + '\n')
        plot_group(directory, selected, [p for p in points if p['key'] == key], labels, args.stat, args.formats)
    print(f'Analyzed {len(cases)} runs. Tables: {output / "runs.csv"}, {output / "aggregate.csv"}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
