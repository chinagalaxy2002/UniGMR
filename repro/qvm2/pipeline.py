"""Train and evaluate the QV-M²-GMR backbone suite."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from backbone_groups import BACKBONE_GROUPS, METHODS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from soccergmr.checkpoint import run_lock
from soccergmr.io import dump_json, read_json


STAGES = {
    'stage1': ('run_stage1.py', 260, 50),
    'stage2': ('run_stage2_geq.py', 200, 20),
}


def run_job(root, stage, backbone, method, device, archive_epochs):
    entry, epochs, patience = STAGES[stage]
    log = root / 'logs' / f'{stage}_{backbone}_{method}.log'
    command = [
        sys.executable, '-u', str(HERE / entry),
        '--exp-root', str(root), '--backbone', backbone, '--method', method,
        '--device', device, '--max-epochs', str(epochs), '--patience', str(patience),
    ]
    command.append('--resume')
    if archive_epochs:
        command.append('--archive-epochs')
    print(f'{stage} {backbone}/{method} on {device}: {log}', flush=True)
    with log.open('a', encoding='utf-8') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    marker = root / 'runs' / stage / backbone / method / 'complete.json'
    if result.returncode or not marker.is_file():
        raise RuntimeError(f'{stage} {backbone}/{method} did not complete. See {log}')
    record = read_json(marker)
    if record.get('status') != 'complete' or (
        stage == 'stage2' and record.get('exact_localization_parity') is not True
    ):
        raise RuntimeError(f'Invalid completion record: {marker}')


def run_stage(root, stage, group, devices, jobs_per_device, archive_epochs):
    assignments = {device: [] for device in devices}
    for index, backbone in enumerate(BACKBONE_GROUPS[group]):
        for offset, method in enumerate(METHODS):
            device = devices[(index + offset) % len(devices)]
            assignments[device].append((backbone, method))
    with ThreadPoolExecutor(max_workers=jobs_per_device * len(devices)) as pool:
        # Process one lane per concurrent slot so each device has its own limit.
        def lane(device, jobs):
            for backbone, method in jobs:
                run_job(root, stage, backbone, method, device, archive_epochs)

        futures = [
            pool.submit(lane, device, jobs[slot::jobs_per_device])
            for device, jobs in assignments.items()
            for slot in range(min(len(jobs), jobs_per_device))
        ]
        for job in futures:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--group', choices=BACKBONE_GROUPS, default='all')
    parser.add_argument('--phase', choices=('full', 'stage1', 'stage2', 'summary'), default='full')
    parser.add_argument('--devices', nargs='+', default=['cuda:0'])
    parser.add_argument('--jobs-per-device', type=int, default=1)
    parser.add_argument('--archive-epochs', action='store_true')
    parser.add_argument('--with-rotations', action='store_true',
                        help='Evaluate the prepared 20 splits after the fixed-test summary.')
    args = parser.parse_args()
    if args.jobs_per_device < 1 or len(set(args.devices)) != len(args.devices):
        parser.error('Use unique devices and a positive --jobs-per-device.')
    if args.with_rotations and args.phase not in ('full', 'summary'):
        parser.error('--with-rotations requires --phase full or summary.')
    root = args.work_root.resolve()
    if args.with_rotations:
        rotations = root / 'rotation20'
        for path in ('manifest.json', 'union.jsonl', 'features/.extraction/VERIFIED.json'):
            if not (rotations / path).is_file():
                raise FileNotFoundError(f'Prepare and verify the rotation suite first: {rotations / path}')
    audit = root / 'data' / 'annotations' / 'SPLIT_AUDIT.json'
    if read_json(audit).get('passed') is not True:
        raise ValueError(f'Dataset audit failed: {audit}')
    (root / 'logs').mkdir(exist_ok=True)
    with run_lock(root / 'logs'):
        for stage in STAGES:
            if args.phase in ('full', stage):
                run_stage(root, stage, args.group, args.devices, args.jobs_per_device, args.archive_epochs)
        if args.phase in ('full', 'summary'):
            subprocess.run([
                sys.executable, str(HERE / 'evaluate_and_summarize.py'),
                '--exp-root', str(root), '--group', args.group,
            ], check=True)
            if args.with_rotations:
                for backbone in BACKBONE_GROUPS[args.group]:
                    subprocess.run([
                        sys.executable, str(HERE / 'rotation' / 'evaluate.py'),
                        '--work-root', str(root), '--backbone', backbone,
                        '--device', args.devices[0],
                    ], check=True)
            dump_json(root / 'results' / f'PIPELINE_COMPLETE_{args.group}.json', {
                'status': 'complete', 'backbones': list(BACKBONE_GROUPS[args.group]),
                'rotation_sets': 20 if args.with_rotations else 0,
            })


if __name__ == '__main__':
    main()
