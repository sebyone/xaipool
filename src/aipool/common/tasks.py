"""Chiavi Redis condivise da gateway, manager vLLM e vision worker."""

TASK_TTL_S = 3600


def task_key(task_id: str) -> str:
    return f"task:{task_id}"


def blob_key(task_id: str) -> str:
    return f"blob:{task_id}"


def inflight_key(owner: str) -> str:
    return f"inflight:{owner}"


def state_key(owner: str) -> str:
    return f"state:{owner}"
