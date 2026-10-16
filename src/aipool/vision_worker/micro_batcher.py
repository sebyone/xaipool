import time


def collect_batch(r, queue: str, max_size: int, max_wait_ms: int) -> list[str]:
    """Preleva fino a max_size task_id da `queue`, aspettando al massimo max_wait_ms.

    La finestra parte dal primo prelievo; se il batch e' pieno ritorna subito.
    Il chiamante lo invoca quando la coda e' non vuota, quindi di norma il primo LPOP restituisce gia' dati.
    """
    deadline = time.monotonic() + max_wait_ms / 1000
    ids: list[str] = []
    while len(ids) < max_size:
        got = r.lpop(queue, max_size - len(ids))  # LPOP con count (Redis >= 6.2): un round-trip per N item
        if got:
            ids.extend(got)
            continue
        if time.monotonic() >= deadline:
            break
        time.sleep(0.002)
    return ids
