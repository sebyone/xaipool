"""python -m aipool.external.main"""
import asyncio
import logging

from aipool.common.config import load_config
from aipool.external.worker import ExternalWorker


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(ExternalWorker(load_config()).run())


if __name__ == "__main__":
    main()
