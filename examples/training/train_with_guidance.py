"""Run the CPU training example with the same options as cfd-regional train-demo."""

import sys

from cfd_regional.cli import main


if __name__ == "__main__":
    main(["train-demo", *sys.argv[1:]])
