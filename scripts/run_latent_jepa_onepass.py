#!/usr/bin/env python3
"""Operational entry point for the auditable latent/token one-pass SFT comparison."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postraining.latent_jepa.sft_onepass import main

if __name__ == "__main__":
    main()
