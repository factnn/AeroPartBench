"""Run the four-cell example with the same options as cfd-regional score-demo."""

import sys

from cfd_regional.cli import main


if __name__ == "__main__":
    main(["score-demo", *sys.argv[1:]])
