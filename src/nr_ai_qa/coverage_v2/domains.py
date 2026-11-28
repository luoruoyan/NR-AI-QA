"""The declared, controlled PUSCH test sub-domain for V2.1."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParameterDomain:
    parameter: str
    partition_id: str
    domain: Any
    representative_values: tuple
    boundary_values: tuple
    selection_reason: str
    spec_or_sdk_basis: str


MCS_VALUES = tuple(range(10))
MCS_PAIRWISE_VALUES = (0, 2, 4, 9)
PRB_RANGE = tuple(range(1, 274))
PRB_REPRESENTATIVES = (1, 8, 32, 100, 273)
DMRS_IDS = (41, 42)
RX_ANTENNAS = (1, 2)
THREE_WAY_MCS = (0, 4, 9)
THREE_WAY_PRB = (8, 32, 273)
THREE_WAY_DMRS = DMRS_IDS
FIXED_PROFILE = {
    "num_symbols": 12,
    "channel_type": "awgn",
    "single_ue": True,
    "single_layer": True,
    "mapping_type": "A",
    "rv": 0,
}


def parameter_domains() -> tuple[ParameterDomain, ...]:
    return (
        ParameterDomain("mcs", "MCS_0_TO_9", list(MCS_VALUES), MCS_VALUES, (0, 9),
                        "Controlled MCS Table 1 subset implemented by the project profile.",
                        "TS 38.214 V17.13.0 Table 5.1.3.1-1; Stage 2 profile limits MCS to 0-9."),
        ParameterDomain("num_prbs", "PRB_1_TO_273", [1, 273], PRB_REPRESENTATIVES, (1, 273),
                        "Five representative resource partitions; not exhaustive over 273 values.",
                        "TS 38.214 allocation domain; PuschCase and Stage 2 SDK profile."),
        ParameterDomain("dmrs_config.scrambling_id", "DMRS_ID_41_42", [41, 42], DMRS_IDS, DMRS_IDS,
                        "Two controlled scrambling IDs used in golden and mismatch checks.",
                        "TS 38.211 sequence identity input; SDK-supported tested profile."),
        ParameterDomain("num_rx_ant", "RX_ANT_1_2", [1, 2], RX_ANTENNAS, RX_ANTENNAS,
                        "Supported one- and two-branch receiver profile.",
                        "PuschRxPipelineFactory tested contract and PuschCase schema."),
    )
