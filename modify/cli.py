"""Preprocess, train and evaluate MODIFy on the Eadro experiment protocol."""

from eadro.cli import main as run_baseline

from .model import MODIFy


def main():
    run_baseline(model_class=MODIFy, model_name='modify')


if __name__ == '__main__':
    main()
