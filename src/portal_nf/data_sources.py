from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSource:
    name: str
    uuid: str
    official_rows: int
    citation_url: str
    expected_csv_suffix: str


SOURCES: dict[str, DatasetSource] = {
    "NF-UNSW-NB15-v3": DatasetSource(
        name="NF-UNSW-NB15-v3",
        uuid="abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f",
        official_rows=2_365_424,
        citation_url="https://espace.library.uq.edu.au/view/UQ:6e0eda1",
        expected_csv_suffix="NF-UNSW-NB15-v3.csv",
    ),
    "NF-ToN-IoT-v3": DatasetSource(
        name="NF-ToN-IoT-v3",
        uuid="343e2e8c-6e6e-4a0c-813d-a46acea1b7f4",
        official_rows=22_339_021,
        citation_url="https://espace.library.uq.edu.au/view/UQ:44d7c5e",
        expected_csv_suffix="NF-ToN-IoT-v3.csv",
    ),
    "NF-BoT-IoT-v3": DatasetSource(
        name="NF-BoT-IoT-v3",
        uuid="db0187cc-1f78-4215-8e34-303364498866",
        official_rows=16_940_496,
        citation_url="https://espace.library.uq.edu.au/view/UQ:73c4ebc",
        expected_csv_suffix="NF-BoT-IoT-v3.csv",
    ),
    "NF-CSE-CIC-IDS2018-v3": DatasetSource(
        name="NF-CSE-CIC-IDS2018-v3",
        uuid="4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22",
        official_rows=8_392_401,
        citation_url="https://espace.library.uq.edu.au/view/UQ:ece9b83",
        expected_csv_suffix="NF-CICIDS2018-v3.csv",
    ),
}


RAW_COLUMNS = [
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "IPV4_SRC_ADDR",
    "L4_SRC_PORT",
    "IPV4_DST_ADDR",
    "L4_DST_PORT",
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "IN_PKTS",
    "OUT_BYTES",
    "OUT_PKTS",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DURATION_OUT",
    "MIN_TTL",
    "MAX_TTL",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
    "Label",
    "Attack",
]

CATEGORICAL_CARDINALITIES = {
    "L4_SRC_PORT": 4096,
    "L4_DST_PORT": 4096,
    "PROTOCOL": 256,
    "L7_PROTO": 2048,
    "TCP_FLAGS": 512,
    "CLIENT_TCP_FLAGS": 512,
    "SERVER_TCP_FLAGS": 512,
    "ICMP_TYPE": 512,
    "ICMP_IPV4_TYPE": 512,
    "DNS_QUERY_TYPE": 1024,
    "FTP_COMMAND_RET_CODE": 512,
    "SRC_SCOPE": 16,
    "DST_SCOPE": 16,
    "SAME_SUBNET_24": 2,
    "SCOPE_PAIR": 256,
}

CATEGORICAL_COLUMNS = list(CATEGORICAL_CARDINALITIES)

EXCLUDED_COLUMNS = {
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "Label",
    "Attack",
    *CATEGORICAL_CARDINALITIES.keys(),
}

NUMERIC_COLUMNS = [column for column in RAW_COLUMNS if column not in EXCLUDED_COLUMNS]

FAMILY_NAMES = [
    "benign",
    "availability",
    "reconnaissance",
    "credential_access",
    "exploitation",
    "malware",
    "other",
]


def attack_family(attack: str) -> int:
    normalized = attack.strip().lower().replace("-", " ").replace("_", " ")
    if normalized in {"benign", "normal", "0"}:
        return 0
    if any(token in normalized for token in ("ddos", "dos", "flood")):
        return 1
    if any(token in normalized for token in ("scan", "recon", "analysis")):
        return 2
    if any(token in normalized for token in ("brute", "password", "credential")):
        return 3
    if any(
        token in normalized
        for token in (
            "inject",
            "exploit",
            "fuzzer",
            "shellcode",
            "web",
            "infiltration",
            "xss",
        )
    ):
        return 4
    if any(
        token in normalized
        for token in ("bot", "backdoor", "ransom", "worm", "malware")
    ):
        return 5
    return 6
