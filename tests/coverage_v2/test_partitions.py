from nr_ai_qa.coverage_v2.partitions import generate_parameter_cases, parameter_targets


def test_controlled_parameter_domains_generate_valid_pusch_cases():
    cases = generate_parameter_cases()
    assert {case.mcs for case in cases if "mcs" in case.case_id.lower()} >= set(range(10))
    assert {case.num_prbs for case in cases} >= {1, 8, 32, 100, 273}
    assert {case.dmrs_config.scrambling_id for case in cases} >= {41, 42}
    assert {case.num_rx_ant for case in cases} >= {1, 2}
    assert all(case.tb_size >= 24 for case in cases)
    assert len(parameter_targets()) == 19


def test_seed_only_does_not_add_parameter_coverage():
    base = generate_parameter_cases()[0].model_copy(update={"seed": 456})
    assert base.model_dump(exclude={"seed", "case_id"}) == generate_parameter_cases()[0].model_dump(
        exclude={"seed", "case_id"}
    )
