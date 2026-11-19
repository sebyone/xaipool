"""python -m aipool.classifier.main --instance modera   (nel venv `jev`)"""
import argparse
import logging

from aipool.common.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from aipool.classifier.worker import ClassifierWorker

    ClassifierWorker(load_config(), args.instance).run()


if __name__ == "__main__":
    main()
