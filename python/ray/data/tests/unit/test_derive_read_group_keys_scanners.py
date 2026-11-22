"""Which scanners ``DeriveReadGroupKeys`` may group. Plans only, no cluster."""

import pyarrow as pa
import pyarrow.fs as pafs
import pytest

from ray.data._internal.datasource_v2.common.hive_partition_grouper import (
    HivePartitionGrouper,
)
from ray.data._internal.datasource_v2.formats.csv.csv_datasource_v2 import CsvScanner
from ray.data._internal.datasource_v2.formats.delta.delta_scanner import DeltaScanner
from ray.data._internal.datasource_v2.formats.json.json_datasource_v2 import (
    JsonScanner,
)
from ray.data._internal.datasource_v2.formats.orc.orc_scanner import OrcScanner
from ray.data._internal.datasource_v2.formats.parquet.parquet_datasource_v2 import (
    make_row_group_bin_packer,
)
from ray.data._internal.datasource_v2.formats.parquet.parquet_scanner import (
    ParquetScanner,
)
from ray.data._internal.logical.interfaces import LogicalPlan
from ray.data._internal.logical.operators import ListFiles, ReadFiles, Repartition
from ray.data._internal.logical.rules import DeriveReadGroupKeys
from ray.data.context import DataContext
from ray.data.datasource.partitioning import Partitioning, PartitionStyle

_SCHEMA = pa.schema([("v", pa.int64()), ("k", pa.string())])


def _apply_rule(scanner_cls):
    """Run the rule on ``groupby("k")`` over a hive read by ``scanner_cls``."""
    filesystem = pafs.LocalFileSystem()
    listing = ListFiles(
        paths=["/data"],
        file_indexer=None,
        filesystem=filesystem,
        source_paths=["/data"],
        file_partitioner=make_row_group_bin_packer(shuffle=None),
    )
    read = ReadFiles(
        datasource_name="test",
        scanner=scanner_cls(
            schema=_SCHEMA,
            filesystem=filesystem,
            partitioning=Partitioning(PartitionStyle.HIVE, field_names=["k"]),
        ),
        schema=_SCHEMA,
        parallelism=-1,
        input_dependencies=[listing],
    )
    group_by = Repartition(
        num_outputs=None,
        shuffle=True,
        keys=["k"],
        sort=True,
        input_dependencies=[read],
    )
    context = DataContext()
    context.enable_hive_key_read_grouping = True
    plan = DeriveReadGroupKeys().apply(LogicalPlan(dag=group_by, context=context))
    ops = list(plan.dag.post_order_iter())
    (new_listing,) = [op for op in ops if isinstance(op, ListFiles)]
    (new_read,) = [op for op in ops if isinstance(op, ReadFiles)]
    return new_listing, new_read


def test_parquet_read_is_grouped():
    listing, read = _apply_rule(ParquetScanner)

    assert isinstance(listing.file_partitioner, HivePartitionGrouper)
    assert read.scanner.group_keys == ("k",)


@pytest.mark.parametrize(
    "scanner_cls", [CsvScanner, JsonScanner, OrcScanner, DeltaScanner]
)
def test_other_scanners_are_left_ungrouped(scanner_cls):
    listing, read = _apply_rule(scanner_cls)

    assert not isinstance(listing.file_partitioner, HivePartitionGrouper)
    assert getattr(read.scanner, "group_keys", None) is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
