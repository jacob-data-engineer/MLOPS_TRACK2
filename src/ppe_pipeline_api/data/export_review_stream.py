"""Read-only review progress, streamed with cancellation and bounded workers."""
import asyncio
import json
import queue
import threading
import time
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from . import export_estimate

_slots = threading.BoundedSemaphore(2)


class ReviewCancelled(Exception):
    pass


def review_response(options):
    if not _slots.acquire(blocking=False):
        raise HTTPException(409, 'Two package reviews are already running. Try again when one finishes.')
    events = queue.Queue()
    cancelled = threading.Event()
    lock = threading.Lock()
    last = [0.0, '']

    def progress(stage, completed, total):
        if cancelled.is_set():
            raise ReviewCancelled()
        with lock:
            now = time.monotonic()
            if stage != last[1] or completed == total or now - last[0] >= .2:
                events.put({'type': 'progress', 'stage': stage, 'completed': completed, 'total': total,
                            'percent': round(100 * completed / total) if total else None})
                last[:] = [now, stage]

    def work():
        try:
            result = export_estimate.estimate(**options, progress=progress)
            events.put({'type': 'complete', 'result': result})
        except ReviewCancelled:
            pass
        except Exception as exc:
            events.put({'type': 'error', 'detail': str(exc)})
        finally:
            events.put(None)
            _slots.release()

    async def stream():
        threading.Thread(target=work, name='export-review', daemon=True).start()
        try:
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(.1)
                    continue
                if event is None:
                    break
                yield json.dumps(event) + '\n'
        finally:
            cancelled.set()

    return StreamingResponse(stream(), media_type='application/x-ndjson',
                             headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})
