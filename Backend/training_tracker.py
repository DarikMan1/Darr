"""
training_tracker.py
────────────────────
Shared in-memory progress tracker for all model training runs.
Both training scripts and Django views import from this module.
Because Django runs in a single process, this dict is shared safely
across threads via a Lock.
"""

import threading
import time

_lock = threading.Lock()


def _blank():
    return {
        'active':        False,
        'epoch':         0,       # current epoch (1-based)
        'total_epochs':  0,
        'batch':         0,       # current batch (1-based)
        'total_batches': 0,       # max batches per epoch (capped)
        'percent':       0.0,     # 0.0 – 100.0
        'loss':          None,
        'accuracy':      None,
        'speed':         0.0,     # samples / second
        'eta_seconds':   None,    # estimated seconds remaining
        'status':        'idle',  # 'idle' | 'running' | 'done' | 'error'
        'start_time':    None,
        'log':           [],      # last 6 status lines
    }


PROGRESS = {
    'QCNN':        _blank(),
    'CNN':         _blank(),
    'CatDog_QCNN': _blank(),
    'CatDog_CNN':  _blank(),
    'Face_QCNN':   _blank(),
    'Face_CNN':    _blank(),
}


def start_training(key: str, total_epochs: int, total_batches: int):
    """Call at the very start of a training run."""
    with _lock:
        PROGRESS[key] = {
            **_blank(),
            'active':        True,
            'total_epochs':  total_epochs,
            'total_batches': total_batches,
            'status':        'running',
            'start_time':    time.time(),
        }
        _append_log(key, f"🚀 Training started — {total_epochs} epochs × {total_batches} batches")


def update_batch(key: str, epoch: int, batch: int, loss: float, accuracy: float, speed: float):
    """Call after every batch step."""
    with _lock:
        p = PROGRESS[key]
        total_steps = p['total_epochs'] * p['total_batches']
        done_steps  = (epoch - 1) * p['total_batches'] + batch
        percent     = min(99.9, done_steps / max(1, total_steps) * 100)

        remaining_steps = total_steps - done_steps
        eta = int(remaining_steps / speed * 16) if speed > 0 else None  # rough ETA (sec)

        p['epoch']       = epoch
        p['batch']       = batch
        p['percent']     = round(percent, 1)
        p['loss']        = round(loss, 4)
        p['accuracy']    = round(accuracy, 2)
        p['speed']       = round(speed, 1)
        p['eta_seconds'] = eta


def update_epoch(key: str, epoch: int, loss: float, accuracy: float):
    """Call at the end of each epoch with final epoch metrics."""
    with _lock:
        _append_log(key, f"Epoch {epoch}: loss={loss:.4f}  acc={accuracy:.1f}%")


def finish_training(key: str, best_accuracy: float, best_loss: float):
    """Call when training is completely finished."""
    with _lock:
        p = PROGRESS[key]
        elapsed = round(time.time() - (p['start_time'] or time.time()))
        p['active']      = False
        p['percent']     = 100.0
        p['accuracy']    = round(best_accuracy, 2)
        p['loss']        = round(best_loss, 4)
        p['eta_seconds'] = 0
        p['status']      = 'done'
        _append_log(key, f"✅ Done in {elapsed}s — best acc: {best_accuracy:.1f}%")


def error_training(key: str, message: str):
    """Call if training crashed."""
    with _lock:
        p = PROGRESS[key]
        p['active'] = False
        p['status'] = 'error'
        _append_log(key, f"❌ Error: {message}")


def get_progress(key: str) -> dict:
    with _lock:
        return dict(PROGRESS[key])


def get_all_progress() -> dict:
    with _lock:
        return {k: dict(v) for k, v in PROGRESS.items()}


# ── internal helper ────────────────────────────────────────────────────────────
def _append_log(key: str, line: str):
    """Append a line to the log (keep last 8 entries, no lock — must hold lock)."""
    PROGRESS[key]['log'].append(line)
    PROGRESS[key]['log'] = PROGRESS[key]['log'][-8:]
