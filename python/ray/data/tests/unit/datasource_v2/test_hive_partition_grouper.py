import pytest

from ray.data._internal.datasource_v2.common.hive_partition_grouper import (
    HivePartitionGrouper,
)
from ray.data._internal.datasource_v2.interfaces.file_manifest import (
    FileChunk,
    FileManifest,
)
from ray.data.block import BlockAccessor
from ray.data.datasource.partitioning import Partitioning


def _manifest(paths):
    return FileManifest.construct_manifest(
        paths=paths,
        sizes=[1] * len(paths),
        chunk_metadatas=[None] * len(paths),
    )


def _groups(grouper):
    grouper.finalize()
    groups = []
    while grouper.has_partition():
        groups.append(sorted(str(p) for p in grouper.next_partition().paths))
    return groups


def test_group_keys_groups_only_by_the_named_keys():
    grouper = HivePartitionGrouper(
        Partitioning("hive"),
        group_keys=("k",),
    )
    grouper.add_input(
        _manifest(["k=a/d=1/f0.parquet", "k=a/d=2/f1.parquet", "k=b/d=1/f2.parquet"])
    )

    assert _groups(grouper) == [
        ["k=a/d=1/f0.parquet", "k=a/d=2/f1.parquet"],
        ["k=b/d=1/f2.parquet"],
    ]


def test_without_group_keys_every_hive_key_splits_groups():
    grouper = HivePartitionGrouper(Partitioning("hive"))
    grouper.add_input(_manifest(["k=a/d=1/f0.parquet", "k=a/d=2/f1.parquet"]))

    assert _groups(grouper) == [
        ["k=a/d=1/f0.parquet"],
        ["k=a/d=2/f1.parquet"],
    ]


def test_path_missing_a_group_key_is_an_error():
    grouper = HivePartitionGrouper(Partitioning("hive"), group_keys=("d",))
    grouper.add_input(_manifest(["k=a/d=1/f0.parquet", "k=b/f1.parquet"]))

    with pytest.raises(ValueError, match="no hive value for group key"):
        grouper.finalize()


def test_group_key_that_is_not_a_hive_field_is_rejected_up_front():
    with pytest.raises(ValueError, match="not hive keys of the dataset"):
        HivePartitionGrouper(
            Partitioning("hive", field_names=["k", "d"]),
            group_keys=("x",),
        )


def test_null_partition_sorts_before_values_instead_of_failing():
    grouper = HivePartitionGrouper(
        Partitioning("hive", null_fallback="__NULL__"),
        group_keys=("k",),
    )
    grouper.add_input(
        _manifest(["k=a/f0.parquet", "k=__NULL__/f1.parquet", "k=b/f2.parquet"])
    )

    assert _groups(grouper) == [
        ["k=__NULL__/f1.parquet"],
        ["k=a/f0.parquet"],
        ["k=b/f2.parquet"],
    ]


def _chunked_manifest(sizes_by_path, peak=None, matched_rows=None):
    """One row group per path, of the given decoded size."""
    chunks = [
        FileChunk(
            unit_ids=(0,),
            num_rows=1,
            size_bytes=size,
            peak_decoded_memory_bytes=peak,
            matched_rows=matched_rows,
        ).to_metadata()
        for size in sizes_by_path.values()
    ]
    return FileManifest.construct_manifest(
        paths=list(sizes_by_path), sizes=[1] * len(chunks), chunk_metadatas=chunks
    )


def _grouper(max_group_bytes=None):
    return HivePartitionGrouper(
        Partitioning("hive"), group_keys=("k",), max_group_bytes=max_group_bytes
    )


def test_group_over_the_limit_is_an_error_that_names_the_key():
    grouper = _grouper(max_group_bytes=100)
    # Each file is under the limit; only the key's total is over it.
    grouper.add_input(
        _chunked_manifest({"k=big/0.parquet": 60, "k=big/1.parquet": 60, "k=s/0": 5})
    )
    with pytest.raises(ValueError, match="k=big.*enable_hive_key_read_grouping"):
        grouper.finalize()


def test_group_at_the_limit_is_accepted():
    grouper = _grouper(max_group_bytes=120)
    grouper.add_input(_chunked_manifest({"k=big/0.parquet": 60, "k=big/1.parquet": 60}))
    assert len(_groups(grouper)) == 1


def test_whole_file_counts_its_size_on_disk():
    # Without chunk metadata the file size is the only size known.
    grouper = _grouper(max_group_bytes=1)
    grouper.add_input(_manifest(["k=a/0.parquet", "k=a/1.parquet"]))
    with pytest.raises(ValueError, match="k=a"):
        grouper.finalize()


def test_chunks_answered_from_metadata_do_not_count():
    # A count reads no data, however large the key is.
    grouper = _grouper(max_group_bytes=1)
    grouper.add_input(_chunked_manifest({"k=a/0.parquet": 60}, matched_rows=10))
    assert len(_groups(grouper)) == 1


@pytest.mark.parametrize(
    "peak,expected",
    # The larger of the decode peak and two copies of the group.
    [(500, 1000), (70, 240), (None, 240)],
)
def test_each_group_requests_memory_for_its_own_size(peak, expected):
    grouper = _grouper()
    grouper.add_input(
        _chunked_manifest({"k=a/0": 60, "k=a/1": 60, "k=b/0": 0}, peak=peak)
    )
    grouper.finalize()
    block = grouper.next_partition().as_block()
    metadata = BlockAccessor.for_block(block).get_metadata()
    assert metadata.consumer_memory_bytes == expected
