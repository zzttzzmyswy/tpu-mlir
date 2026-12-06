"""Run and compare the fixed Qwen4 text2 prompt against two single BModels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

if __package__:
    from .prefill import BLOCK
else:
    from prefill import BLOCK

TEXT2_IDS = (
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045,
    846, 198, 126876, 97530, 96389, 12512, 96556, 98987, 10119, 3709, 96227, 100535,
    12512, 95887, 179576, 248046, 198, 248045, 74455, 198, 248068, 248069, 95887,
)


def run(args, mode, ids, dry=False):
    deployment = args.baseline if mode == 'row' else args.candidate
    stem = f'{mode}-{len(ids)}-dry' if dry else mode
    cmd = [
        sys.executable, str(Path(__file__).with_name('prefill_sim.py')),
        '--model', str(deployment / 'model.bmodel'),
        '--manifest', str(deployment / 'model-manifest.json'), '--config', str(args.config),
        '--ids', ','.join(map(str, ids)), '--out', str(args.out / f'{stem}.json'),
    ]
    if mode == 'block':
        cmd.append('--block')
    if dry:
        cmd.append('--dry-run')
    else:
        cmd.extend(('--trace', '--logits-out', str(args.out / f'{stem}.npy')))
        if args.layerwise:
            cmd.extend(('--layerwise', '--progress'))
            if args.scratch:
                cmd.extend(('--scratch', str(args.scratch)))
    with (args.out / f'{stem}.log').open('w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def compare(folder, config):
    reports = [(folder / f'{mode}.json') for mode in ('row', 'block')]
    row, block = [json.loads(path.read_text()) for path in reports]
    if row['dry_run'] or block['dry_run'] or row['ids'] != list(TEXT2_IDS) or block['ids'] != row['ids']:
        raise ValueError('Comparison requires two completed forwards of the fixed text2 request')

    baseline, candidate = [np.load(path.with_suffix('.npy')) for path in reports]
    expected_shape = (1, config['text_config']['vocab_size'])
    for report, logits in zip((row, block), (baseline, candidate)):
        if logits.shape != expected_shape or logits.dtype != np.float32 or not np.isfinite(logits).all():
            raise ValueError(f'Expected finite FP32 logits of shape {expected_shape}')
        if hashlib.sha256(logits.tobytes()).hexdigest() != report['digest']:
            raise ValueError(f'{report["mode"]} logits digest differs from its run report')
    if not row['trace'] or not block['trace']:
        raise ValueError('Both runs must include cross-block and tail state traces')
    text = config['text_config']
    boundaries = (*range(BLOCK, len(TEXT2_IDS), BLOCK), len(TEXT2_IDS))
    required = {f'lexical/{n}' for n in boundaries}
    for layer, kind in enumerate(text['layer_types']):
        fields = ['residual']
        if kind == 'full_attention':
            fields += ['qsa_compressed', 'qsa_group_hidden', 'qsa_group_cos', 'qsa_group_sin',
                       'qsa_keys', 'qsa_values']
            required.update(f'{layer}/{n}/qsa_indices' for n in range(1, len(TEXT2_IDS) + 1))
        else:
            fields += ['conv_history', 'recurrent_state']
        # The checkpoint numbers PLE layers from one. BModel graph names start at zero.
        if layer + 1 in text['ple_layer_ids']:
            fields.append('ple_history')
        required.update(f'{layer}/{n}/{field}' for n in boundaries for field in fields)

    keys = sorted(required | row['trace'].keys() | block['trace'].keys())
    mismatches = [key for key in keys if key not in row['trace'] or
                  row['trace'][key] != block['trace'].get(key)]
    vocab_exact = int(np.count_nonzero(baseline.view(np.uint32) == candidate.view(np.uint32)))
    result = dict(
        token=[row['token'], block['token']], vocab_elements=baseline.size, vocab_exact=vocab_exact,
        max_abs=float(np.max(np.abs(baseline.astype(np.float64) - candidate))),
        digest=[row['digest'], block['digest']], compared_trace_entries=len(keys),
        mismatched_trace_entries=mismatches,
        paths={report['mode']: {key: report[key] for key in ('seconds', 'calls', 'bytes')}
               for report in (row, block)},
        exact=(row['token'] == block['token'] and vocab_exact == baseline.size and not mismatches),
    )
    (folder / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result['exact']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, help='Baseline deployment directory')
    parser.add_argument('--candidate', type=Path, help='Block-prefill deployment directory')
    parser.add_argument('--config', type=Path, required=True, help='Official model configuration')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--layerwise', action='store_true', help='Limit memory use by loading one stage')
    parser.add_argument('--scratch', type=Path, help='Parent for temporary extracted networks')
    parser.add_argument('--dry-run', action='store_true', help='Run only the metadata dispatch checks')
    parser.add_argument('--compare-only', action='store_true', help='Compare existing row and block outputs')
    args = parser.parse_args()
    if args.dry_run and args.compare_only:
        parser.error('Choose either --dry-run or --compare-only')
    if not args.compare_only:
        if not args.baseline or not args.candidate:
            parser.error('--baseline and --candidate are required to replay')
        args.out.mkdir(parents=True, exist_ok=True)
        for mode in ('row', 'block'):
            for n in (8, 9, 37):
                run(args, mode, TEXT2_IDS[:n], dry=True)
        if args.dry_run:
            return 0
        for mode in ('row', 'block'):
            run(args, mode, TEXT2_IDS)
    return 0 if compare(args.out, json.loads(args.config.read_text())) else 1


if __name__ == '__main__':
    sys.exit(main())
