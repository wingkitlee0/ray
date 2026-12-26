"""Unit tests for the disk shuffle's recovery bookkeeping."""

from typing import cast

import numpy as np
import pyarrow as pa
import pytest

from ray.data._internal.execution.operators.shuffle_operators import (
    disk_shuffle_recovery as recovery,
    disk_shuffle_runtime as runtime,
)


def test_replayed_map_output_replaces_table_entries():
    """``_replace_map_outputs`` drops dead nodes, grows live ones and commits the
    replays' tokens."""
    dead = runtime._NodeFile("s", "dead", "/dead")
    live = runtime._NodeFile("s", "live", "/live")
    live_sizes = np.array([5, 9])
    live_sizes.setflags(write=False)  # as read from the object store
    table = runtime._NodeTable(
        sizes_by_node={dead: np.array([3, 3]), live: live_sizes},
        committed_token_by_map_id={0: 100, 1: 101},
        schema=pa.schema([("id", pa.int64())]),
    )
    replayed = runtime.ShuffleHandle(
        shuffle_id="s",
        node_id="live",
        path="/live",
        record_ends=np.array([8, 0]),
        attempt_token=200,
        schema=None,
    )

    new = cast(
        runtime._NodeTable,
        recovery._replace_map_outputs(table, {0: replayed}, alive={"live"}),
    )

    assert {n: s.tolist() for n, s in new["sizes_by_node"].items()} == {live: [8, 9]}
    assert new["committed_token_by_map_id"] == {0: 200, 1: 101}
    assert new["schema"] == table["schema"]
    # The old table is still in use by other reducers.
    assert table["committed_token_by_map_id"] == {0: 100, 1: 101}
    assert live_sizes.tolist() == [5, 9]


def test_record_digest_depends_on_content_not_flush_order():
    def digest(*records):
        out = runtime._RecordDigest()
        for partition_id, data in records:
            out.update(partition_id, pa.py_buffer(data))
        return out.hexdigest()

    base = digest((0, b"ab"), (0, b"cd"), (1, b"x"))
    # Partitions are flushed in the order their first row arrives.
    assert digest((1, b"x"), (0, b"ab"), (0, b"cd")) == base
    # Rows reordered within a partition, or moved to another one.
    assert digest((0, b"cd"), (0, b"ab"), (1, b"x")) != base
    assert digest((0, b"ab"), (1, b"cd"), (1, b"x")) != base


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
