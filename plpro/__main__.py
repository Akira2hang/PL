"""Enables ``python -m plpro`` as the batch CLI entry point."""

from plpro.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
