"""Prepare a DrivAerStar vehicle with the same options as cfd-regional prepare-star."""

import sys

from cfd_regional.cli import main


if __name__ == "__main__":
    main(["prepare-star", *sys.argv[1:]])
