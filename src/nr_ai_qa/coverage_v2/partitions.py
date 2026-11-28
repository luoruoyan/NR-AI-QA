"""Strict PuschCase generation for controlled parameter partitions."""

from itertools import product

from nr_ai_qa.coverage_v2.domains import DMRS_IDS, MCS_VALUES, PRB_REPRESENTATIVES, RX_ANTENNAS
from nr_ai_qa.qa.oracle import mcs_parameters
from nr_ai_qa.qa.pusch_oracle import expected_tbs, validate_case
from nr_ai_qa.schemas.pusch_case import PuschCase


REQUIREMENTS = ["NR-PUSCH-MCS-TBS", "NR-PUSCH-MAPPING", "SDK-PUSCH-IO"]


def build_case(*, case_id: str, mcs: int, num_prbs: int, dmrs_id: int = 41,
               num_rx_ant: int = 2, test_type: str = "golden", seed: int = 2101,
               snr_db: float = 30.0, samples: int = 1,
               requirement_ids: list[str] | None = None) -> PuschCase:
    q, _ = mcs_parameters(mcs)
    if q != 2:
        raise ValueError("V2.1 declares only the controlled QPSK MCS 0-9 subset")
    raw = {
        "kind": "pusch", "case_id": case_id,
        "requirement_ids": requirement_ids or REQUIREMENTS,
        "test_type": test_type, "mcs": mcs,
        "tb_size": expected_tbs(mcs, num_prbs), "num_prbs": num_prbs,
        "num_rx_ant": num_rx_ant, "num_symbols": 12,
        "dmrs_config": {"scrambling_id": dmrs_id}, "channel_type": "awgn",
        "snr_db": snr_db, "seed": seed, "num_transport_blocks": samples,
        "risk_tags": ["coverage_v2_1"],
    }
    return validate_case(raw)


def parameter_targets() -> list[dict]:
    targets = []
    for value in MCS_VALUES:
        qm, rate = mcs_parameters(value)
        targets.append({"parameter": "mcs", "partition_id": f"MCS_{value}", "value": value,
                        "Qm": qm, "target_code_rate": rate})
    for value in PRB_REPRESENTATIVES:
        targets.append({"parameter": "num_prbs", "partition_id": f"PRB_{value}", "value": value})
    for value in DMRS_IDS:
        targets.append({"parameter": "dmrs_config.scrambling_id", "partition_id": f"DMRS_{value}", "value": value})
    for value in RX_ANTENNAS:
        targets.append({"parameter": "num_rx_ant", "partition_id": f"RX_{value}", "value": value})
    return targets


def generate_parameter_cases() -> list[PuschCase]:
    cases = []
    for index, target in enumerate(parameter_targets()):
        case_id = f"V21-PARAM-{target['partition_id']}"
        cases.append(build_case(
            case_id=case_id, mcs=target["value"] if target["parameter"] == "mcs" else 4,
            num_prbs=target["value"] if target["parameter"] == "num_prbs" else 32,
            dmrs_id=target["value"] if target["parameter"] == "dmrs_config.scrambling_id" else 41,
            num_rx_ant=target["value"] if target["parameter"] == "num_rx_ant" else 2,
            seed=2101 + index,
        ))
    return cases


def enumerate_parameter_values() -> list[dict]:
    return [dict(mcs=m, num_prbs=p, dmrs_id=d, num_rx_ant=a)
            for m, p, d, a in product(MCS_VALUES, PRB_REPRESENTATIVES, DMRS_IDS, RX_ANTENNAS)]
