import time
import uuid

from aipool.common.tasks import TASK_TTL_S, blob_key, blob_n_key, task_key


async def enqueue(r, rb, *, model: str, instance: str, queue: str, payload: str | None = None,
                  blob: bytes | None = None, blobs: list[bytes] | None = None) -> str:
    """Registra il task e lo mette in coda. r: client testo, rb: client binario."""
    task_id = uuid.uuid4().hex
    pipe = r.pipeline()
    fields = {"status": "queued", "model": model, "instance": instance, "queue": queue,
              "created_at": time.time()}
    if payload is not None:
        fields["payload"] = payload
    pipe.hset(task_key(task_id), mapping=fields)
    pipe.expire(task_key(task_id), TASK_TTL_S)
    await pipe.execute()
    if blob is not None:
        await rb.set(blob_key(task_id), blob, ex=TASK_TTL_S)
    for n, b in enumerate(blobs or []):  # piu' file per task (moderazione: N immagini)
        await rb.set(blob_n_key(task_id, n), b, ex=TASK_TTL_S)
    await r.rpush(queue, task_id)  # FIFO: RPUSH in coda, LPOP dalla testa
    return task_id
