#!/usr/bin/env python3
"""Operational entry point for the predeclared frozen-critic evaluation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postraining.latent_jepa.frozen_diagnostic import main

if __name__ == "__main__":
    main()
