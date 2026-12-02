"""Run the training example with the same options as aeropartbench train-demo."""

import sys

from aeropartbench.cli import main


if __name__ == "__main__":
    main(["train-demo", *sys.argv[1:]])
