"""Punto di ingresso (usato anche da PyInstaller)."""
import sys

from dicomviewer.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
