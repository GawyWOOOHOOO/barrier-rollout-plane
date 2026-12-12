"""Recompute v2 CPU/GPU run contracts from result, SQLite and checkpoint evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from .store import canonical, sample_id_for
from .tasks_v2 import evaluate, validate_taskset


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def decoded(tokens, backend):
    require(isinstance(tokens, list) and bool(tokens), 'empty/non-list trajectory')
    if backend == "tiny":
        eos, size = 0, 257
        require(all(type(t) is int and 0 <= t < size for t in tokens), "invalid byte token")
        require(eos not in tokens[:-1], 'nonterminal EOS')
        body = tokens[:-1] if tokens[-1] == eos else tokens
        text = bytes(t - 1 for t in body).decode('utf-8', errors='replace')
    elif backend == "hf":
        from transformers import AutoConfig, AutoTokenizer
        from .hf_model import MODEL_NAME, MODEL_REVISION
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                                trust_remote_code=False)
        config = AutoConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                           trust_remote_code=False)
        eos = tokenizer.eos_token_id
        require(all(type(t) is int and 0 <= t < config.vocab_size for t in tokens), 'invalid HF token')
        require(eos not in tokens[:-1], 'nonterminal EOS')
        text = tokenizer.decode(tokens[:-1] if tokens[-1] == eos else tokens,
                                skip_special_tokens=False, clean_up_tokenization_spaces=False)
    else:
        raise AuditError("unknown backend")
    return text, eos


def trajectory(row, cap, backend):
    tokens, probs = row['token_ids'], row['behavior_logprobs']
    require(isinstance(tokens, list) and 0 < len(tokens) <= cap, 'trajectory cap mismatch')
    require(isinstance(probs, list) and len(probs) == len(tokens), 'behavior evidence length')
    require(all(type(p) in (int, float) and math.isfinite(p) and p <= 0 for p in probs),
            'invalid behavior probability')
    text, eos = decoded(tokens, backend)
    require(row['text'] == text, 'token/text mismatch')
    require(row['stop_reason'] == ('eos' if tokens[-1] == eos else 'length'), 'stop reason mismatch')
    require(tokens[-1] == eos or len(tokens) == cap, 'short trajectory without EOS')


def _state_digest(state):
    import torch
    def encoded(value):
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            return [str(cpu.dtype), list(cpu.shape), cpu.reshape(-1).view(torch.uint8).numpy().tobytes().hex()]
        if isinstance(value, dict):
            return [[str(k), encoded(v)] for k, v in sorted(value.items(), key=lambda item: str(item[0]))]
        if isinstance(value, (list, tuple)):
            return [encoded(v) for v in value]
        return value
    return digest(encoded(state))



def _replay_tiny(result, manifest, semantics, checkpoint):
    """Independently rebuild every CPU policy/Adam barrier from raw evidence."""
    import torch
    from .text_policy_v2 import make_policy
    from .window_v2 import tensor_bytes_sha256
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = make_policy('tiny', result['seed'])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=manifest['learning_rate'])
    offset, maximum_error = 0, 0.0
    for window in result['history']:
        require(window['policy_id'] == f"{window['update']}:{model.policy_hash()}",
                'historical policy cannot be reconstructed')
        optimizer.zero_grad(set_to_none=True)
        for _ in range(manifest['samples_per_update']):
            row = semantics[offset]
            offset += 1
            sampled = model.sample(row['request']['prompt'], row['request']['max_new_tokens'],
                                   row['request']['seed'])
            require(all(sampled[key] == row[key] for key in
                        ('token_ids', 'behavior_logprobs', 'text', 'stop_reason')),
                    'historical sampled trajectory differs from declared seed')
            scores = model.score(row['request']['prompt'], row['token_ids'])
            claimed = torch.tensor(row['behavior_logprobs'], dtype=scores.dtype)
            error = float((scores.detach() - claimed).abs().max())
            maximum_error = max(error, maximum_error)
            require(error <= manifest['behavior_logprob_atol'], 'historical behavior replay mismatch')
            (-row['reward'] * scores.sum() / manifest['samples_per_update']).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), manifest['gradient_clip'])
        optimizer.step()
        require(model.policy_hash() == window['next_policy_hash'], 'reconstructed policy step differs')
        require(tensor_bytes_sha256(model.state_dict()) == window['parameter_bytes_sha256'],
                'reconstructed per-barrier weights differ')
    require(_state_digest(optimizer.state_dict()) == _state_digest(checkpoint['optimizer']),
            'reconstructed Adam state differs')
    return maximum_error


def audit(output, expected_manifest=None):
    import torch
    from .window_v2 import tensor_bytes_sha256
    output = Path(output)
    result = json.loads((output / 'result.json').read_text())
    identity = json.loads((output / 'run.json').read_text())
    manifest = identity['identity']['manifest']
    require(all(result[key] == identity['identity'][key] for key in ('backend', 'seed', 'scenario')),
            'result logical metadata differs from durable run')
    require(result['arm'] == identity['execution']['arm'], 'arm differs from durable execution')
    validate_taskset(manifest['taskset'])
    if expected_manifest is not None:
        require(manifest == expected_manifest, 'not the expected frozen manifest')
    require(result['manifest_sha256'] == digest(manifest), 'manifest digest mismatch')
    require(result['execution'] == identity['execution'], 'execution identity mismatch')
    require(result['source_sha256'] == identity['execution']['source_sha256'], 'source identity mismatch')
    for name, expected in result['source_sha256'].items():
        source = Path(__file__).resolve().parents[1] / name
        require(hashlib.sha256(source.read_bytes()).hexdigest() == expected, 'measured source changed')
    logical_id, seed = result['logical_id'], result['seed']
    require(logical_id == 'v2-' + digest(identity['identity']), 'logical run identity mismatch')
    require(len(result['history']) == manifest['updates'], 'incomplete update matrix')
    with sqlite3.connect((output / 'rollouts.sqlite').resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        records = [dict(row) for row in db.execute('SELECT * FROM samples ORDER BY seq')]
        events = [dict(row) for row in db.execute('SELECT * FROM events ORDER BY seq')]
    accepted = [r['sample_id'] for r in events if r['kind'] == 'accepted']
    require(len(accepted) == len(set(accepted)), 'duplicate acceptance event')
    expected_count = manifest['updates'] * manifest['samples_per_update']
    require(len(records) == len(accepted) == expected_count, 'missing/extra durable samples')
    by_id = {r['sample_id']: r for r in records}
    semantics, lengths, stops, max_error = [], [], Counter(), 0.0
    for update, window in enumerate(result['history']):
        require(window['update'] == update and window['version_lag'] == window['drops'] == 0,
                'policy lag/drop/update mismatch')
        policy = window['policy_id']
        require(policy.startswith(f'{update}:'), 'incorrect policy version')
        require(len(window['samples']) == manifest['samples_per_update'], 'partial optimizer batch')
        expected_ids = []
        for ordinal, row in enumerate(window['samples']):
            task = manifest['taskset']['train'][(update * manifest['samples_per_update'] + ordinal) % len(manifest['taskset']['train'])]
            cap = manifest['token_caps'][ordinal % len(manifest['token_caps'])]
            key = f'{update:08d}:{ordinal:08d}'
            sid = sample_id_for(logical_id, policy, key)
            expected_ids.append(sid)
            record = by_id[sid]
            request, payload = json.loads(record['request']), json.loads(record['payload'])
            expected_request = {'task_id': task['task_id'], 'prompt': task['prompt'], 'ordinal': ordinal,
                                'max_new_tokens': cap, 'seed': seed * 100000 + update * manifest['samples_per_update'] + ordinal}
            require(request == expected_request, 'request drift or answer leakage')
            require(record['state'] == 'accepted' and record['policy_id'] == policy and record['run_id'] == logical_id,
                    'durable admission identity mismatch')
            require(row['sample_id'] == sid and row['ordinal'] == ordinal and row['version_lag'] == 0,
                    'canonical sample order/identity mismatch')
            require(payload['policy_hash'] == policy.split(':', 1)[1] and payload['task_id'] == task['task_id'],
                    'wrong rollout policy/task')
            trajectory(payload, cap, result['backend'])
            require(all(row[field] == payload[field] for field in ('token_ids', 'behavior_logprobs', 'text', 'stop_reason')),
                    'history differs from durable evidence')
            reward = evaluate(task, payload['text'])
            require(all(row[k] == value for k, value in reward.items()), 'reward recomputation failed')
            require(row['behavior_logprob_max_abs_error'] <= manifest['behavior_logprob_atol'], 'behavior mismatch')
            if row['generation_segment_id'] == row['backward_segment_id']:
                require(row['generation_end_s'] <= row['backward_start_s'], 'backward precedes generation')
            max_error = max(max_error, row['behavior_logprob_max_abs_error'])
            lengths.append(len(payload['token_ids']))
            stops[payload['stop_reason']] += 1
            semantics.append({'sample_key': key, 'policy_id': policy, 'request': request,
                              **{k: payload[k] for k in ('token_ids', 'behavior_logprobs', 'text', 'stop_reason')}, **reward})
        require(window['consumed_sample_ids'] == expected_ids, 'gradient order drift')
        require(window['accepted_tokens'] == sum(len(row['token_ids']) for row in window['samples']), 'window token count')
    require(result['accepted_tokens'] == sum(lengths) and result['durable_accepted_samples'] == expected_count,
            'summary denominator mismatch')
    for name in ('initial_eval', 'final_eval'):
        value = result[name]
        tasks = manifest['taskset']['evaluation']
        require(len(value['rows']) == value['tasks'] == len(tasks), 'evaluation matrix mismatch')
        for task, row in zip(tasks, value['rows']):
            require(row['task_id'] == task['task_id'], 'evaluation task order')
            # Evaluation does not save behavior probabilities; decode and exact reward remain auditable.
            text, eos = decoded(row['token_ids'], result['backend'])
            require(row['text'] == text and len(row['token_ids']) <= manifest['evaluation_max_new_tokens'], 'evaluation text/cap')
            require(row['stop_reason'] == ('eos' if row['token_ids'][-1] == eos else 'length'), 'evaluation stop')
            require(all(row[k] == v for k, v in evaluate(task, text).items()), 'evaluation reward mismatch')
        require(value['reward'] == sum(r['reward'] for r in value['rows']) / len(tasks), 'evaluation mean')
        require(value['valid_format_fraction'] == sum(r['valid_format'] for r in value['rows']) / len(tasks), 'format mean')
    checkpoint = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=False)
    require(checkpoint['next_update'] == manifest['updates'], 'checkpoint not at completed barrier')
    require(tensor_bytes_sha256(checkpoint['model']) == result['final_parameter_bytes_sha256'], 'checkpoint parameter hash')
    require(checkpoint['history'][-1]['next_policy_hash'] == result['final_policy_hash'], 'checkpoint policy hash')
    replay_error = _replay_tiny(result, manifest, semantics, checkpoint) if result['backend'] == 'tiny' else None
    return {'seed': seed, 'arm': result['arm'], 'scenario': result['scenario'], 'backend': result['backend'],
            'manifest_sha256': result['manifest_sha256'], 'source_sha256': result['source_sha256'],
            'runtime_fingerprint': result['runtime_fingerprint'],
            'device_allocation': {k: result['execution'][k] for k in ('learner_device', 'rollout_devices')},
            'accepted_samples': expected_count, 'accepted_tokens': sum(lengths), 'lengths': lengths,
            'stop_reasons': dict(stops), 'duplicate_acceptances': 0, 'version_lag': 0,
            'behavior_logprob_max_abs_error': max_error, 'semantic_trajectories_sha256': digest(semantics),
            'parameter_bytes_sha256': result['final_parameter_bytes_sha256'],
            'optimizer_state_sha256': _state_digest(checkpoint['optimizer']),
            'historical_policy_replayed': result['backend'] == 'tiny',
            'historical_replay_max_abs_error': replay_error,
            'initial_eval': result['initial_eval'], 'final_eval': result['final_eval'],
            'worker_restarts': sum(w['worker_restarts'] for w in result['history']),
            'replayed_samples': sum(not row['newly_accepted_this_segment'] for w in result['history'] for row in w['samples']),
            'training_wall_s_this_segment': result['training_wall_s_this_segment'],
            'run_wall_s_this_segment': result['run_wall_s_this_segment'],
            'note': 'CPU tiny runs demonstrate contracts, not math learning or GPU performance.'}



def validate_case(name, output, execution, audited):
    """Admit only the declared arm/scenario and evidenced owned-process faults."""
    expected = {'sync': ('sync', 'clean', [0]), 'overlap': ('overlap', 'clean', [0]),
                'worker-death': ('overlap', 'worker-death', [0]),
                'learner-restart': ('overlap', 'learner-restart', [-9, 0])}
    require(name in expected, 'unknown case label')
    arm, scenario, exits = expected[name]
    require((audited['arm'], audited['scenario']) == (arm, scenario), 'case arm/scenario mismatch')
    require(execution['invocation_exitcodes'] == exits and
            (execution['arm'], execution['scenario']) == (arm, scenario), 'case invocation mismatch')
    output = Path(output)
    run = json.loads((output / 'run.json').read_text())
    manifest = run['identity']['manifest']
    result = json.loads((output / 'result.json').read_text())
    events = [json.loads(line) for line in (output / 'worker-events.jsonl').read_text().splitlines()]
    killed = [e for e in events if e['kind'] == 'killed_after_stage']
    if name in ('sync', 'overlap'):
        require(not killed and audited['worker_restarts'] == audited['replayed_samples'] == 0,
                'clean case contains fault/replay')
        require(not (output / 'worker-fault.json').exists() and not (output / 'learner-fault.json').exists(),
                'clean case contains a fault marker')
    elif name == 'worker-death':
        marker_path = output / 'worker-fault.json'
        require(marker_path.exists(), 'worker fault marker missing')
        marker = json.loads(marker_path.read_text())
        target = manifest['scenarios'][scenario]['worker_after_stage']
        require(all(marker[k] == target[k] for k in ('update', 'ordinal')), 'worker fault target drift')
        require(marker['boundary'] == 'durable_complete_before_ack', 'wrong worker fault boundary')
        require(len(killed) == 1 and killed[0]['sample_id'] == marker['sample_id'] and
                killed[0]['exitcode'] == -9, 'actual owned worker SIGKILL missing')
        require(audited['worker_restarts'] == 1 and any(e['kind'] == 'restarted' for e in events),
                'worker replacement evidence missing')
        sample = result['history'][target['update']]['samples'][target['ordinal']]
        require(sample['sample_id'] == marker['sample_id'] and sample['attempt'] == 1,
                'staged worker payload was regenerated')
    else:
        marker_path = output / 'learner-fault.json'
        require(marker_path.exists(), 'learner fault marker missing')
        marker = json.loads(marker_path.read_text())
        target = manifest['scenarios'][scenario]['learner_after_accept']
        require(all(marker[k] == target[k] for k in ('update', 'ordinal')), 'learner fault target drift')
        require(marker['boundary'] == 'backward_and_accept_before_checkpoint', 'wrong learner fault boundary')
        require(audited['replayed_samples'] == target['ordinal'] + 1, 'accepted prefix was not replayed')
        rows = result['history'][target['update']]['samples']
        require(rows[target['ordinal']]['sample_id'] == marker['sample_id'], 'learner marker identity mismatch')
        require(all(not row['newly_accepted_this_segment'] for row in rows[:target['ordinal'] + 1]),
                'resumed prefix was accepted twice')
        require(all(row['generation_segment_id'] != row['backward_segment_id']
                    for row in rows[:target['ordinal'] + 1]), 'restart segment evidence missing')
    return True


def compare(left, right):
    for field in ('seed', 'backend', 'manifest_sha256', 'source_sha256', 'runtime_fingerprint',
                  'device_allocation', 'semantic_trajectories_sha256',
                  'parameter_bytes_sha256', 'optimizer_state_sha256', 'initial_eval', 'final_eval'):
        require(left[field] == right[field], f'matched comparison differs: {field}')
    return {'exact_semantic_trajectories': True, 'exact_parameters': True, 'exact_optimizer': True,
            'exact_evaluation': True, 'version_lag': 0, 'duplicate_acceptances': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--manifest')
    parser.add_argument('--compare')
    args = parser.parse_args()
    expected = json.loads(Path(args.manifest).read_text()) if args.manifest else None
    result = audit(args.output, expected)
    if args.compare:
        result['comparison'] = compare(result, audit(args.compare, expected))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
