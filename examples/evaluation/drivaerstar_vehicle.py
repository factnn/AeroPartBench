"""Prepare a DrivAerStar vehicle with the same options as aeropartbench prepare-star."""

import sys

from aeropartbench.cli import main


if __name__ == "__main__":
    main(["prepare-star", *sys.argv[1:]])
