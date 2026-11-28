"""Capture official SDK MCS/TBS return values for supplied pinned case inputs."""
import argparse
import json
from pathlib import Path

from aerial.phy5g.ldpc import get_mcs, get_tb_size
from nr_ai_qa.coverage_v2.evidence import canonical_sha256
from nr_ai_qa.qa.pusch_oracle import validate_case


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cases = json.loads(Path(args.input).read_text())
    rows = []
    for raw in cases:
        case = validate_case(raw)
        order, rate = get_mcs(case.mcs, 1)
        dmrs = [int(i == case.dmrs_config.symbol) for i in range(14)]
        tbs = get_tb_size(mod_order=order, code_rate=rate, dmrs_syms=dmrs,
                          num_prbs=case.num_prbs, start_sym=2,
                          num_symbols=case.num_symbols, num_layers=1)
        rows.append({'case_id': case.case_id, 'input_sha256': canonical_sha256(raw),
                     'sdk_qm': int(order), 'sdk_rate_numerator': int(rate), 'sdk_tbs': int(tbs),
                     'sdk_api': ['aerial.phy5g.ldpc.get_mcs', 'aerial.phy5g.ldpc.get_tb_size']})
    Path(args.output).write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
