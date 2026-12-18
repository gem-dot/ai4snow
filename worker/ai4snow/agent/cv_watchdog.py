"""Stop a verified CV process group when its owning service disappears.

The pipe is held only by the service. A normal completion writes D; EOF without
that byte means the service died. Never signal an unverified/reused PID.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def main() -> int:
    fd, pid, task = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    message = os.read(fd, 1)
    os.close(fd)
    if message == b'D':
        return 0
    try:
        command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True, timeout=3, check=False).stdout
        if os.getpgid(pid) != pid or 'run_ski_pipeline.py' not in command or task not in command:
            return 2
        os.killpg(pid, signal.SIGTERM)
        time.sleep(2)
        try:
            # Revalidate the leader before issuing SIGKILL; if it exited, the
            # remaining group is not signalled to avoid PID-reuse accidents.
            command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True, timeout=3, check=False).stdout
            if os.getpgid(pid) == pid and 'run_ski_pipeline.py' in command and task in command:
                os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except (OSError, subprocess.SubprocessError):
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
