"""Prepare, train and evaluate STAR on matched service windows."""

from art.cli import ForecastMethod, main

from .model import STAR, diagnose


if __name__ == '__main__':
    main(ForecastMethod('star', STAR, diagnose))
