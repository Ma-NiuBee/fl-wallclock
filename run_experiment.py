"""CLI: run one federated-learning simulation and write results/<name>/history.csv."""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fedsim.simulator import Config, Simulator


def main():
    p = argparse.ArgumentParser(description="Wall-clock federated learning simulator")
    for f in dataclasses.fields(Config):
        if f.type is float:
            p.add_argument("--" + f.name, type=float, default=f.default)
        elif f.type is int:
            p.add_argument("--" + f.name, type=int, default=f.default)
        else:
            p.add_argument("--" + f.name, type=str, default=f.default)
    args = p.parse_args()
    cfg = Config(**vars(args))
    Simulator(cfg).run()


if __name__ == "__main__":
    main()
