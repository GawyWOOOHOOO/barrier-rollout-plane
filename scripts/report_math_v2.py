#!/usr/bin/env python3
"""Export closed CPU milestone runs after durable and historical-policy audit."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rollout_plane.audit_v2 import audit, compare, validate_case


def overlap_seconds(result):
    total = 0.0
    for window in result['history']:
        for backward in window['samples']:
            intervals = []
            for generation in window['samples']:
                if backward['backward_segment_id'] == generation['generation_segment_id']:
                    left = max(backward['backward_start_s'], generation['generation_start_s'])
                    right = min(backward['backward_end_s'], generation['generation_end_s'])
                    if right > left:
                        intervals.append((left, right))
            merged = []
            for left, right in sorted(intervals):
                if merged and left <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
                else:
                    merged.append((left, right))
            total += sum(right - left for left, right in merged)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--manifest', default='configs/math-v2.json')
    args = parser.parse_args()
    results, out = Path(args.results), Path(args.output)
    manifest_path = ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text())
    execution = json.loads((results / 'execution.json').read_text())
    by_case = {row['case']: row for row in execution['case_runs']}
    expected_codes = {'sync': [0], 'overlap': [0], 'worker-death': [0], 'learner-restart': [-9, 0]}
    if set(by_case) != set(expected_codes):
        raise ValueError('complete four-case CPU milestone required')
    audits, raw, metrics = {}, {}, {}
    for name, codes in expected_codes.items():
        if by_case[name]['invocation_exitcodes'] != codes:
            raise ValueError('actual owned process fault evidence missing')
        audits[name] = audit(results / name, manifest)
        validate_case(name, results / name, by_case[name], audits[name])
        if audits[name]['backend'] != 'tiny':
            raise ValueError('this report is explicitly a CPU byte-fixture milestone')
        result = json.loads((results / name / 'result.json').read_text())
        if result['execution']['learner_device'] != 'cpu' or result['execution']['rollout_devices'] != ['cpu', 'cpu']:
            raise ValueError('CPU-only report received another allocation')
        with sqlite3.connect((results / name / 'rollouts.sqlite').resolve().as_uri() + '?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            records = [dict(r) for r in db.execute('SELECT sample_id,run_id,policy_id,sample_key,request,state,attempt,payload FROM samples ORDER BY seq')]
            events = [dict(r) for r in db.execute('SELECT * FROM events ORDER BY seq')]
        for record in records:
            for key in ('request', 'payload'):
                record[key] = json.loads(record[key])
        for event in events:
            event['detail'] = json.loads(event['detail'])
        raw[name] = {'result': result, 'durable_samples': records, 'durable_events': events,
                     'external_execution': by_case[name]}
        metrics[name] = {'samples': audits[name]['accepted_samples'], 'tokens': audits[name]['accepted_tokens'],
            'training_wall_s_this_segment': result['training_wall_s_this_segment'],
            'external_all_invocations_s': by_case[name]['external_total_wall_s'],
            'learner_wait_s_this_segment': sum(w['learner_sample_wait_s'] for w in result['history'][result['segment_first_update']:]),
            'backward_s_this_segment': sum(w['backward_s'] for w in result['history'][result['segment_first_update']:]),
            'checkpoint_s_this_segment': sum(w.get('checkpoint_s', 0) for w in result['history'][result['segment_first_update']:]),
            'backward_generation_interval_overlap_s': overlap_seconds(result),
            'worker_restarts': audits[name]['worker_restarts'], 'replayed_samples': audits[name]['replayed_samples'],
            'initial_reward': result['initial_eval']['reward'], 'final_reward': result['final_eval']['reward'],
            'initial_valid_format': result['initial_eval']['valid_format_fraction'],
            'final_valid_format': result['final_eval']['valid_format_fraction']}
    comparisons = {name: compare(audits['sync'], audits[name])
                   for name in ('overlap', 'worker-death', 'learner-restart')}
    encoded = json.dumps(raw, sort_keys=True, allow_nan=False).encode()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'raw-cpu-evidence.json.gz').write_bytes(gzip.compress(encoded, mtime=0))
    compact = {'schema': 2, 'stage': 'CPU contract/fault milestone; no GPU math/performance result',
               'manifest_file_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
               'raw_evidence_sha256': hashlib.sha256(encoded).hexdigest(), 'metrics': metrics,
               'audits': audits, 'comparisons': comparisons,
               'limits': ['one matched CPU seed17, not a performance confidence interval',
                 'all math rewards/format rates zero for the untrained byte fixture',
                 'all eight seed17 completions hit their caps; EOS covered by separate adapter tests',
                 'historical CPU policies/Adam steps replayed from immutable seed and raw trajectory evidence',
                 'pretrained HF/GPU path unexecuted; real pretrained parity smoke required',
                 'fault external wall includes killed invocation and resume; resumed-only rate is not recovery throughput']}
    (out / 'cpu-milestone.json').write_text(json.dumps(compact, indent=2) + '\n')
    rows = ['# CPU milestone metrics (diagnostic, not GPU speedup)', '',
            '| Case | Samples / tokens | Training segment s | All invocation wall s | Worker restarts | Replayed accepted samples |',
            '|---|---:|---:|---:|---:|---:|']
    for name, row in metrics.items():
        rows.append(f"| {name} | {row['samples']} / {row['tokens']} | {row['training_wall_s_this_segment']:.3f} | {row['external_all_invocations_s']:.3f} | {row['worker_restarts']} | {row['replayed_samples']} |")
    rows.extend(['', 'Learner-restart training time is the resumed invocation only; full external wall retains both invocations.',
                 'Every case has identical token/probability/reward evidence, parameters, Adam state and frozen evaluation after audit.',
                 'Zero duplicates, zero policy lag, zero replay log-probability mismatch; this does not imply math learning.',
                 'Actual CPU backward/generation interval overlap: sync0; overlap' + f"{metrics['overlap']['backward_generation_interval_overlap_s']:.6f}s."])
    (out / 'cpu-metrics.md').write_text('\n'.join(rows) + '\n')
    print('Four closed CPU runs independently audited and exported.')


if __name__ == '__main__':
    main()
