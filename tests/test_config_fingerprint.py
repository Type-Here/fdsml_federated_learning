"""Tests for the grid-search deduplication.

Both failure modes cost real money: over-fingerprinting re-queues the lab's
entire previous grid, under-fingerprinting silently skips an experiment we meant
to run. Neither is visible in the output until hours later.
"""

from config_fingerprint import (
    EXTRA_FINGERPRINT_KEYS,
    PARTITION_ALPHA_SENTINEL,
    PARTITION_UNIT_SENTINEL,
    get_config_fingerprint,
    normalize_partition_keys,
)

# The set the grid search actually uses, minus the model-specific axes that do
# not matter here.
KEYS = set(EXTRA_FINGERPRINT_KEYS) | {"aggregation_algorithm", "num_clients", "seed"}


def fingerprint(entry):
    """Normalise then fingerprint, exactly as both call sites do."""
    entry = dict(entry)
    normalize_partition_keys(entry)
    return get_config_fingerprint(entry, KEYS)


# ---------------------------------------------------------------------------
# The under-fingerprinting failure: distinct experiments must stay distinct
# ---------------------------------------------------------------------------

def test_different_alpha_is_a_different_run():
    """Without this the non-IID sweep would run once and skip the rest."""
    a = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": 0.1})
    b = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": 0.5})
    assert a != b


def test_different_partition_unit_is_a_different_run():
    tracks = fingerprint({"partition_strategy": "dirichlet", "partition_unit": "track"})
    images = fingerprint({"partition_strategy": "dirichlet", "partition_unit": "image"})
    assert tracks != images


def test_dirichlet_and_stratified_are_different_runs():
    iid = fingerprint({"partition_strategy": "stratified"})
    skewed = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": 0.5})
    assert iid != skewed


def test_a_subsampled_smoke_run_is_not_the_full_run():
    full = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": 0.5})
    smoke = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": 0.5,
                         "max_units_per_class": 2})
    assert full != smoke


# ---------------------------------------------------------------------------
# The over-fingerprinting failure: the lab's existing rows must still match
# ---------------------------------------------------------------------------

def test_an_old_csv_row_matches_a_new_stratified_run():
    """Rows predating these keys are IID runs and must not be re-queued.

    The CSV row has no partition columns at all; the generated config has them
    as real types. Both must land on the same fingerprint.
    """
    old_row = {"aggregation_algorithm": "FedAvg", "num_clients": "4"}
    new_config = {"aggregation_algorithm": "FedAvg", "num_clients": 4,
                  "partition_strategy": "stratified", "dirichlet_alpha": 0.5,
                  "partition_unit": "track"}
    assert fingerprint(old_row) == fingerprint(new_config)


def test_alpha_is_ignored_when_the_split_is_not_dirichlet():
    """A stratified run has one fingerprint, not one per alpha value."""
    first = fingerprint({"partition_strategy": "stratified", "dirichlet_alpha": 0.1})
    second = fingerprint({"partition_strategy": "stratified", "dirichlet_alpha": 1.0})
    assert first == second


def test_partition_unit_is_ignored_when_the_split_is_not_dirichlet():
    first = fingerprint({"partition_strategy": "stratified", "partition_unit": "track"})
    second = fingerprint({"partition_strategy": "stratified", "partition_unit": "image"})
    assert first == second


def test_string_and_numeric_values_agree():
    """CSV rows are strings, generated configs are not. They must still match."""
    from_csv = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": "0.5",
                            "num_clients": "8"})
    from_config = fingerprint({"partition_strategy": "dirichlet", "dirichlet_alpha": 0.5,
                               "num_clients": 8})
    assert from_csv == from_config


# ---------------------------------------------------------------------------
# normalize_partition_keys itself
# ---------------------------------------------------------------------------

def test_normalisation_pins_the_sentinels():
    entry = {"partition_strategy": "stratified", "dirichlet_alpha": 0.1,
             "partition_unit": "image"}
    normalize_partition_keys(entry)
    assert entry["dirichlet_alpha"] == PARTITION_ALPHA_SENTINEL
    assert entry["partition_unit"] == PARTITION_UNIT_SENTINEL


def test_normalisation_backfills_dirichlet_defaults():
    entry = {"partition_strategy": "dirichlet"}
    normalize_partition_keys(entry)
    assert entry["dirichlet_alpha"] == 0.5
    assert entry["partition_unit"] == "track"


def test_normalisation_does_not_touch_an_explicit_dirichlet_config():
    entry = {"partition_strategy": "dirichlet", "dirichlet_alpha": 0.1,
             "partition_unit": "image"}
    normalize_partition_keys(entry)
    assert entry["dirichlet_alpha"] == 0.1
    assert entry["partition_unit"] == "image"


def test_a_config_with_no_partition_keys_defaults_to_stratified():
    entry = {}
    normalize_partition_keys(entry)
    assert entry["partition_strategy"] == "stratified"

# ---------------------------------------------------------------------------
# The hierarchical topology
# ---------------------------------------------------------------------------
from config_fingerprint import (  # noqa: E402
    HIERARCHY_DEFAULTS,
    normalize_feddisco_keys,
    normalize_hierarchy_keys,
)


def full_fingerprint(entry):
    """All the normalisations the grid search applies, hierarchy first."""
    entry = dict(entry)
    normalize_hierarchy_keys(entry)
    normalize_partition_keys(entry)
    normalize_feddisco_keys(entry)
    return get_config_fingerprint(entry, KEYS)


STAR_ROW = {"aggregation_algorithm": "FedAvg", "num_clients": 8,
            "partition_strategy": "dirichlet", "dirichlet_alpha": 0.1}


def hier(**overrides):
    entry = dict(STAR_ROW, topology="hierarchical", num_edges=2, cloud_period=3,
                 edge_grouping="similar")
    entry.update(overrides)
    return entry


def test_rows_written_before_the_hierarchy_still_match_a_star_run():
    assert full_fingerprint(STAR_ROW) == full_fingerprint(dict(STAR_ROW, topology="star"))


def test_hierarchy_dials_mean_nothing_under_the_star():
    assert full_fingerprint(dict(STAR_ROW, num_edges=4, cloud_period=10)) == \
        full_fingerprint(STAR_ROW)


def test_a_hierarchical_run_is_not_its_star_twin():
    """Without the topology keys the grid would skip every hierarchical run as done."""
    assert full_fingerprint(hier()) != full_fingerprint(STAR_ROW)


def test_each_hierarchy_axis_makes_a_distinct_run():
    base = full_fingerprint(hier())
    for change in ({"cloud_period": 5}, {"edge_grouping": "diverse"},
                   {"num_edges": 4}, {"cloud_aggregation_algorithm": "FedDisco"}):
        assert full_fingerprint(hier(**change)) != base, change


def test_cloud_rule_defaults_to_the_edge_rule():
    assert full_fingerprint(hier()) == \
        full_fingerprint(hier(cloud_aggregation_algorithm="FedAvg"))


def test_feddisco_dials_survive_when_only_the_cloud_runs_feddisco():
    entry = hier(cloud_aggregation_algorithm="FedDisco", feddisco_a=0.5, feddisco_b=0.1)
    normalize_hierarchy_keys(entry)
    normalize_feddisco_keys(entry)
    assert (entry["feddisco_a"], entry["feddisco_b"]) == (0.5, 0.1)


def test_feddisco_dials_survive_in_either_normalisation_order():
    entry = hier(cloud_aggregation_algorithm="FedDisco")
    normalize_feddisco_keys(entry)
    normalize_hierarchy_keys(entry)
    assert entry["feddisco_a"] != -1.0


def test_feddisco_dials_are_still_pinned_when_no_level_uses_feddisco():
    entry = hier(feddisco_a=0.5)
    normalize_hierarchy_keys(entry)
    normalize_feddisco_keys(entry)
    assert entry["feddisco_a"] == -1.0


def test_hierarchy_defaults_mirror_the_code_that_reads_them():
    from hierarchy import spec_from_config
    spec = spec_from_config({"topology": "hierarchical", "num_clients": 8,
                             "global_epoch": 30, "aggregation_algorithm": "FedAvg"})
    assert (spec.num_edges, spec.cloud_period, spec.edge_grouping) == (
        HIERARCHY_DEFAULTS["num_edges"], HIERARCHY_DEFAULTS["cloud_period"],
        HIERARCHY_DEFAULTS["edge_grouping"])
