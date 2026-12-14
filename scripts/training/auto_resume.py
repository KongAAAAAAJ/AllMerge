"""Shared process supervision for epoch-checkpoint training entrypoints."""
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def _checkpoint_epoch(path):
    import torch
    return int(torch.load(path, map_location='cpu', weights_only=True)['epoch'])


def _run_attempt(command):
    """A fresh interpreter owns CUDA and DataLoader resources for each attempt."""
    process = subprocess.Popen(command, cwd=ROOT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0,
        start_new_session=os.name != 'nt')
    try:
        return process.wait()
    except KeyboardInterrupt:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait()
        raise


def auto_resume(output_dir, target, initial_resume, worker_command, run_attempt=None):
    """Normal exits (including patience) finish; only failed attempts restart."""
    output = Path(output_dir)
    run_attempt = run_attempt or _run_attempt
    if initial_resume is None and output.exists() and any(output.glob('*.pt')):
        raise ValueError('--auto-resume from scratch requires an output directory without checkpoints')
    output.mkdir(parents=True, exist_ok=True)
    completed = _checkpoint_epoch(initial_resume) if initial_resume else 0
    last = output / 'last.pt'
    # An explicit initial resume may differ from an existing output checkpoint.
    # Do not adopt the old output file unless this run replaces it.
    old_last_stamp = (last.stat().st_mtime_ns, last.stat().st_size) if last.exists() else None
    resume = initial_resume
    attempt = no_progress = 0
    try:
        while completed < target:
            attempt += 1
            command = list(worker_command)
            if resume:
                command.extend(['--resume', str(resume)])
            print(f'[AUTO RESUME] attempt={attempt} resume={resume or "scratch"} '
                  f'completed={completed}/{target} no_progress={no_progress}/3', flush=True)
            code = run_attempt(command)
            latest = None
            if last.exists():
                stamp = (last.stat().st_mtime_ns, last.stat().st_size)
                if stamp != old_last_stamp or (initial_resume and Path(initial_resume) == last):
                    latest = last
            epoch = _checkpoint_epoch(latest) if latest else completed
            advanced = epoch > completed
            completed = max(completed, epoch)
            if code == 0:
                print(f'[AUTO RESUME] attempt={attempt} exit=0 completed={completed}/{target}; '
                      'normal completion (including patience early stopping)', flush=True)
                return 0
            no_progress = 0 if advanced else no_progress + 1
            print(f'[AUTO RESUME] attempt={attempt} exit={code} completed={completed}/{target} '
                  f'no_progress={no_progress}/3', flush=True)
            if completed >= target:
                break
            if no_progress >= 3:
                print('[AUTO RESUME] stopped: three failed attempts without a new saved epoch', flush=True)
                return 1
            resume = str(latest) if latest else initial_resume
            print(f'[AUTO RESUME] restarting in 10s from {resume or "scratch"}', flush=True)
            time.sleep(10)
        print(f'[AUTO RESUME] target reached: completed={completed}/{target}', flush=True)
        return 0
    except KeyboardInterrupt:
        print('[AUTO RESUME] interrupted by user; no restart', flush=True)
        return 130

