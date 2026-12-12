#!/usr/bin/env python3
"""Run matched CPU semantics and actual owned-process fault scenarios; no GPU."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--manifest', default='configs/math-v2.json')
    args = parser.parse_args()
    out = Path(args.output)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise ValueError('output exists; preserve evidence and use a new directory')
    out.mkdir(parents=True)
    manifest_path = ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text())
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    rows = []
    for name, arm, scenario in [('sync', 'sync', 'clean'), ('overlap', 'overlap', 'clean'),
                                ('worker-death', 'overlap', 'worker-death'),
                                ('learner-restart', 'overlap', 'learner-restart')]:
        command = [sys.executable, '-m', 'rollout_plane.window_v2', '--manifest', str(manifest_path),
                   '--output', str(out / name), '--arm', arm, '--backend', 'tiny',
                   '--seed', '17', '--scenario', scenario, '--rollout-devices', 'cpu,cpu']
        began = time.monotonic()
        codes, invocation_walls = [], []
        for invocation in range(2 if scenario == 'learner-restart' else 1):
            invocation_start = time.monotonic()
            with (out / f'{name}-{invocation}.stdout.log').open('w') as stdout, (out / f'{name}-{invocation}.stderr.log').open('w') as stderr:
                result = subprocess.run(command + (['--resume'] if invocation else []),
                                        cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                        timeout=manifest['timeout_seconds'] + 120)
            invocation_walls.append(time.monotonic() - invocation_start)
            codes.append(result.returncode)
            expected = -signal.SIGKILL if scenario == 'learner-restart' and not invocation else 0
            if result.returncode != expected:
                raise RuntimeError(f'{name} invocation {invocation} exit {result.returncode}; inspect saved stderr')
        rows.append({'case': name, 'arm': arm, 'scenario': scenario, 'invocation_exitcodes': codes, 'invocation_wall_s': invocation_walls,
                     'external_total_wall_s': time.monotonic() - began})
        print(json.dumps(rows[-1]), flush=True)
    (out / 'execution.json').write_text(json.dumps({'schema': 2, 'backend': 'tiny',
        'hardware': 'local CPU only, two owned rollout processes, one thread each',
        'case_runs': rows, 'note': 'CPU fault/contract evidence, not GPU speed or math learning.'}, indent=2) + '\n')
    from rollout_plane.audit_v2 import audit, compare, validate_case
    audits = {row['case']: audit(out / row['case'], manifest) for row in rows}
    for row in rows:
        validate_case(row['case'], out / row['case'], row, audits[row['case']])
    comparisons = {name: compare(audits['sync'], audits[name])
                   for name in ('overlap', 'worker-death', 'learner-restart')}
    (out / 'audit.json').write_text(json.dumps({'runs': audits, 'comparisons': comparisons}, indent=2) + '\n')
    print('All four CPU scenarios audited; timing is not a GPU comparison.')


if __name__ == '__main__':
    main()
