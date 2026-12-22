#!/usr/bin/env python3
"""CLI: OOD human-audit use case from ood_audit.tex × tokenShap×PO-risk."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from token_shap_po_risk.usecase_ood_human_audit import main

if __name__ == "__main__":
    main()
