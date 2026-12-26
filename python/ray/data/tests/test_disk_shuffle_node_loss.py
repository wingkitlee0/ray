"""The disk-based shuffle must survive losing nodes that hold map output, and
return exactly the rows it would have returned without the loss."""

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ray
from ray._common.test_utils import wait_for_condition
from ray._private.state import actors
from ray.cluster_utils import Cluster
from ray.data.context import DataContext, ShuffleStrategy
from ray.data.tests.conftest import *  # noqa: F401, F403
from ray.tests.conftest import *  # noqa: F401, F403
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

NUM_ROWS = 4000
NUM_KEYS = 40
NUM_BLOCKS = 16
NUM_PARTITIONS = 12


@pytest.fixture
def two_worker_cluster(restore_data_context):
    """A CPU-less head, which runs the driver, and two workers. Every map and
    reduce task runs on a worker, so removing one loses only shuffle work."""
    ray.shutdown()
    cluster = Cluster(
        initialize_head=True,
        head_node_args={
            "num_cpus": 0,
            # Notice a lost node within a few seconds.
            "_system_config": {
                "health_check_initial_delay_ms": 0,
                "health_check_period_ms": 500,
                "health_check_timeout_ms": 1000,
                "health_check_failure_threshold": 4,
            },
        },
    )
    workers = [cluster.add_node(num_cpus=4) for _ in range(2)]
    cluster.wait_for_nodes()
    ray.init(address=cluster.address)
    ctx = DataContext.get_current()
    ctx.shuffle_strategy = ShuffleStrategy.SHUFFLE_V2
    ctx.use_disk_based_hash_shuffle = True
    yield cluster, workers
    ray.shutdown()
    cluster.shutdown()


@ray.remote(num_cpus=0)
class _Events:
    """Named flags and counters that tasks and the test share."""

    def __init__(self):
        self._counts = Counter()

    def add(self, name):
        self._counts[name] += 1
        return self._counts[name]

    def count(self, name):
        return self._counts[name]


@pytest.fixture
def events(two_worker_cluster):
    head = ray.get_runtime_context().get_node_id()
    return _Events.options(  # pyrefly: ignore[missing-attribute]
        scheduling_strategy=NodeAffinitySchedulingStrategy(head, soft=False)
    ).remote()


def _wait_for_event(events, name, count=1, timeout=60):
    def reached() -> bool:
        seen: Any = ray.get(events.count.remote(name))
        return seen >= count

    wait_for_condition(reached, timeout=timeout)


def _add_key(batch):
    batch["k"] = batch["id"] % NUM_KEYS
    return batch


def _source():
    return ray.data.range(NUM_ROWS, override_num_blocks=NUM_BLOCKS)


def _summary(group: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "k": [group["k"].iloc[0]],
            "n": [len(group)],
            "total": [int(group["id"].sum())],
        }
    )


def _slow_summary(group: pd.DataFrame) -> pd.DataFrame:
    time.sleep(0.5)
    return _summary(group)


def _group(ds, fn=_slow_summary, num_partitions=NUM_PARTITIONS):
    return ds.groupby("k", num_partitions=num_partitions).map_groups(
        fn, batch_format="pandas"
    )


def _assert_exact_groups(rows):
    assert sorted((int(r["k"]), int(r["n"]), int(r["total"])) for r in rows) == [
        (k, NUM_ROWS // NUM_KEYS, sum(range(k, NUM_ROWS, NUM_KEYS)))
        for k in range(NUM_KEYS)
    ]


def _alive_shuffle_actors():
    all_actors: Any = actors()
    return [
        actor
        for actor in all_actors.values()
        if actor["State"] == "ALIVE" and "Shuffle" in actor["ActorClassName"]
    ]


def _run_in_thread(fn):
    """Run ``fn`` in a thread; the returned function joins it."""
    executor = ThreadPoolExecutor(1)
    context = DataContext.get_current()

    def run():
        DataContext._set_current(context)
        return fn()

    future = executor.submit(run)
    executor.shutdown(wait=False)
    return lambda: future.result(timeout=150)


def _remove(cluster, node):
    cluster.remove_node(node, allow_graceful=False)


def _consume(ds, on_first_output=lambda: None):
    """Read ``ds`` to the end, calling ``on_first_output`` after its first block."""
    rows = []
    fired = False
    for batch in ds.iter_batches(batch_size=None, batch_format="pandas"):
        rows.extend(batch.to_dict("records"))
        if not fired:
            on_first_output()
            fired = True
    assert fired
    return rows


def test_map_groups_survives_node_loss_in_reduce(two_worker_cluster):
    cluster, workers = two_worker_cluster
    rows = _consume(
        _group(_source().map_batches(_add_key)), lambda: _remove(cluster, workers[0])
    )
    _assert_exact_groups(rows)
    # Neither the coordinator nor a file server outlives the shuffle.
    wait_for_condition(lambda: not _alive_shuffle_actors(), timeout=30)


def test_join_survives_node_loss_in_reduce(two_worker_cluster):
    cluster, workers = two_worker_cluster

    def slow(batch):
        time.sleep(1)
        return batch

    # The right side has the even ids only.
    right = _source().map_batches(
        lambda b: {
            "id": b["id"][b["id"] % 2 == 0],
            "v": b["id"][b["id"] % 2 == 0] * 10,
        }
    )
    ds = (
        _source()
        .join(right, join_type="left_outer", num_partitions=NUM_PARTITIONS, on=("id",))
        .map_batches(slow, batch_size=None)
    )

    rows = _consume(ds, lambda: _remove(cluster, workers[0]))

    actual = Counter(
        (int(r["id"]), None if pd.isna(r["v"]) else int(r["v"])) for r in rows
    )
    assert actual == Counter(
        (i, i * 10 if i % 2 == 0 else None) for i in range(NUM_ROWS)
    )


def test_sort_survives_node_loss_in_reduce(two_worker_cluster):
    cluster, workers = two_worker_cluster

    def scramble(batch):
        batch["s"] = (batch["id"] * 7919) % NUM_ROWS
        return batch

    def slow(batch):
        time.sleep(1)
        return batch

    ds = _source().map_batches(scramble).sort("s").map_batches(slow, batch_size=None)
    rows = _consume(ds, lambda: _remove(cluster, workers[0]))
    assert sorted((int(r["s"]), int(r["id"])) for r in rows) == sorted(
        ((i * 7919) % NUM_ROWS, i) for i in range(NUM_ROWS)
    )


def test_second_node_loss_replays_replayed_maps(two_worker_cluster):
    """The node that took over the first lost node's map tasks dies as well, so
    a map task is replayed twice."""
    cluster, workers = two_worker_cluster

    def lose_both():
        cluster.add_node(num_cpus=4)
        _remove(cluster, workers[0])
        # Enough for the replay to land on the surviving nodes.
        time.sleep(8)
        cluster.add_node(num_cpus=4)
        _remove(cluster, workers[1])

    def very_slow(group):
        time.sleep(2)
        return _summary(group)

    rows = _consume(_group(_source().map_batches(_add_key), very_slow), lose_both)
    _assert_exact_groups(rows)


def test_node_loss_while_maps_are_running(two_worker_cluster, events):
    """Maps finished on the lost node are replayed although the reduce stage has
    not started, i.e. the first table already names a dead node."""
    cluster, workers = two_worker_cluster

    def add_key(batch):
        if batch["id"][0] == 0:
            # Holds the map stage open until the node is gone.
            while ray.get(events.count.remote("removed")) == 0:
                time.sleep(0.1)
        ray.get(events.add.remote("mapped"))
        return _add_key(batch)

    ds = _group(_source().map_batches(add_key), _summary)
    join = _run_in_thread(ds.take_all)
    _wait_for_event(events, "mapped", NUM_BLOCKS - 1)
    time.sleep(1)
    _remove(cluster, workers[0])
    ray.get(events.add.remote("removed"))
    _assert_exact_groups(join())


def test_replayed_map_needs_lost_upstream_blocks(two_worker_cluster):
    """The writer is a separate task from the map before it, whose output blocks
    were freed long before the node died."""
    cluster, workers = two_worker_cluster

    def pad(batch):
        batch = _add_key(batch)
        # Large enough to live in the object store.
        batch["pad"] = np.zeros((len(batch["id"]), 200), dtype=np.int64)
        return batch

    ds = _source().map_batches(pad, num_cpus=2)
    ds = _group(ds)
    rows = _consume(ds, lambda: _remove(cluster, workers[0]))
    assert "MapBatches(pad)->DiskHashShuffleMap" not in ds.stats()
    _assert_exact_groups(rows)


def test_finished_reducer_output_is_lost(two_worker_cluster):
    """Ray Core replays reducers whose output blocks were on the lost node, with
    the arguments, and so the node table, of their first run."""
    cluster, workers = two_worker_cluster

    def slow(batch):
        time.sleep(0.5)
        return batch

    def wide(group):
        out = _summary(group)
        # Large enough to live in the object store.
        out["pad"] = [b"x" * 200_000]
        return out

    # The non-fused, serial consumer leaves finished reducers' blocks queued.
    ds = _group(_source().map_batches(_add_key), wide).map_batches(
        slow, batch_size=None, num_cpus=2, concurrency=1
    )
    rows = _consume(ds, lambda: _remove(cluster, workers[0]))
    _assert_exact_groups(rows)


def _nondeterministic_key(batch):
    batch["k"] = np.random.default_rng().integers(0, NUM_KEYS, len(batch["id"]))
    return batch


def test_nondeterministic_map_fails_after_output(two_worker_cluster):
    """Rows would move between a finished partition and one still to run."""
    cluster, workers = two_worker_cluster
    with pytest.raises(Exception, match="wrote different data than the first time"):
        _consume(
            _group(_source().map_batches(_nondeterministic_key)),
            lambda: _remove(cluster, workers[0]),
        )


def test_nondeterministic_map_recovers_before_output(two_worker_cluster, events):
    """No reducer has emitted yet, so all of them can use the replayed data."""
    cluster, workers = two_worker_cluster

    def key(batch):
        ray.get(events.add.remote("mapped"))
        if batch["id"][0] == 0:
            while ray.get(events.count.remote("removed")) == 0:
                time.sleep(0.1)
        return _nondeterministic_key(batch)

    # Few enough partitions that none is empty: the driver answers empty ones
    # itself, which counts as output.
    ds = _group(_source().map_batches(key), _summary, num_partitions=4)
    join = _run_in_thread(ds.take_all)
    _wait_for_event(events, "mapped", NUM_BLOCKS)
    time.sleep(1)
    _remove(cluster, workers[0])
    ray.get(events.add.remote("removed"))
    rows = join()
    assert sum(r["n"] for r in rows) == NUM_ROWS
    assert sum(r["total"] for r in rows) == sum(range(NUM_ROWS))
    assert len({r["k"] for r in rows}) == len(rows)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
