"""Concise status & GPU monitor for the automated Stage 1-3 background pipeline."""
from __future__ import annotations
from pathlib import Path
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = ROOT / 'logs_smoke' / 'STAGES_1_3_STATUS.json'


def _pid_alive(pid: int) -> bool:
    try:
        out = subprocess.check_output(['tasklist', '/FI', f'PID eq {pid}'], text=True, stderr=subprocess.DEVNULL)
        return str(pid) in out
    except Exception:
        return False


def main():
    print(f'=== Monitor Check at {time.strftime("%Y-%m-%d %H:%M:%S")} ===')
    if not STATUS_PATH.exists():
        print('No STAGES_1_3_STATUS.json found.')
        return
    st = json.loads(STATUS_PATH.read_text(encoding='utf-8'))
    pid = int(st.get('pid', 0))
    alive = _pid_alive(pid) if pid else False
    print(f"Master: {st.get('master_id')} | Status: {st.get('status')} | PID={pid} (alive={alive})")
    print(f"Started: {st.get('started_at')} | Updated: {st.get('updated_at')}")
    print(f"Current step: {st.get('current_step')} (since {st.get('current_step_started_at')})")
    print(f"Completed steps ({len(st.get('completed_steps', []))}): {[x['step'] for x in st.get('completed_steps', [])]}")

    try:
        gpu = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader'],
            text=True, stderr=subprocess.DEVNULL).strip()
        print(f'GPU: {gpu}')
    except Exception:
        pass

    log_path = ROOT / st.get('log_path', '')
    if log_path.is_file():
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        print('--- Tail (last 12 lines) ---')
        for ln in lines[-12:]:
            print(' ', ln)


if __name__ == '__main__':
    main()
