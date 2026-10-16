import os


def _url() -> str:
    return os.environ.get("REDIS_URL", "redis://localhost:6379/0")


def get_sync(binary: bool = False):
    import redis

    return redis.Redis.from_url(_url(), decode_responses=not binary)


def get_async(binary: bool = False):
    import redis.asyncio as aioredis

    return aioredis.Redis.from_url(_url(), decode_responses=not binary)
