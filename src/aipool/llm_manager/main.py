"""python -m aipool.llm_manager.main --instance llm_large"""
import argparse
import asyncio
import logging

from aipool.common.config import load_config
from aipool.llm_manager.manager import LlmManager


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(LlmManager(load_config(), args.instance).run())


if __name__ == "__main__":
    main()
