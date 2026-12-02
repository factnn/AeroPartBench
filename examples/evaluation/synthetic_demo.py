"""Run the four-cell example with the same options as aeropartbench score-demo."""

import sys

from aeropartbench.cli import main


if __name__ == "__main__":
    main(["score-demo", *sys.argv[1:]])
