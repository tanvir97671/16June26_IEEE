from portal_nf.data_sources import (
    CATEGORICAL_COLUMNS,
    FAMILY_NAMES,
    NUMERIC_COLUMNS,
    RAW_COLUMNS,
    attack_family,
)


def test_feature_partition_is_complete() -> None:
    model_features = set(NUMERIC_COLUMNS) | {
        name for name in CATEGORICAL_COLUMNS if name in RAW_COLUMNS
    }
    expected = set(RAW_COLUMNS) - {
        "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS",
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR",
        "Label",
        "Attack",
    }
    assert model_features == expected


def test_attack_taxonomy_examples() -> None:
    assert FAMILY_NAMES[attack_family("Benign")] == "benign"
    assert FAMILY_NAMES[attack_family("DDoS")] == "availability"
    assert FAMILY_NAMES[attack_family("scanning")] == "reconnaissance"
    assert FAMILY_NAMES[attack_family("password")] == "credential_access"
    assert FAMILY_NAMES[attack_family("Exploits")] == "exploitation"
    assert FAMILY_NAMES[attack_family("Ransomware")] == "malware"

