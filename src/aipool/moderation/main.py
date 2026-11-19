"""python -m aipool.moderation.main --instance modera"""
import argparse
import logging

from aipool.common.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from aipool.moderation.worker import ModerationWorker  # torch/sklearn solo qui

    ModerationWorker(load_config(), args.instance).run()


if __name__ == "__main__":
    main()
