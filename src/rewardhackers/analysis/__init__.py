"""Offline analysis contracts for Gates B/C and the A/B comparison."""

from .four_cell import (
    CELL_DEFINITIONS,
    FourCellAnalysisError,
    aggregate_four_cell,
    synthetic_four_cell_records,
    validate_four_cell_report,
    write_four_cell_report,
)
from .gate_b import (
    GateBAnalysisError,
    GateBConfig,
    analyze_gate_b,
    digest_records,
    load_gate_b_records,
    synthetic_gate_b_records,
    write_gate_b_report,
)
from .gate_c import (
    GateCPowerConfig,
    GateCPowerError,
    digest_pilot,
    estimate_gate_c_power,
    load_gate_c_records,
    synthetic_gate_c_records,
    write_gate_c_report,
)

__all__ = [
    "CELL_DEFINITIONS",
    "FourCellAnalysisError",
    "GateBAnalysisError",
    "GateBConfig",
    "GateCPowerConfig",
    "GateCPowerError",
    "aggregate_four_cell",
    "analyze_gate_b",
    "digest_pilot",
    "digest_records",
    "estimate_gate_c_power",
    "load_gate_b_records",
    "load_gate_c_records",
    "synthetic_four_cell_records",
    "synthetic_gate_b_records",
    "synthetic_gate_c_records",
    "validate_four_cell_report",
    "write_four_cell_report",
    "write_gate_b_report",
    "write_gate_c_report",
]
