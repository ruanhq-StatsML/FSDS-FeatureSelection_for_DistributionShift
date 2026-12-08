#!/usr/bin/env python3
"""CLI entry: low-hanging fruit multimodal audit use case."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from token_shap_po_risk.usecase_multimodal_audit import main

if __name__ == "__main__":
    main()
