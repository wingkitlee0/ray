"""Recovery of the disk shuffle from losing nodes that hold map output.

A map task's files live only on the node it ran on. Each map task also returns
an anchor block that Ray keeps only on that node, so the two are lost together
and Ray Core can be made to redo both. One ``ShuffleRecoveryCoordinator`` actor
per shuffle does that and publishes new node tables, which reducers wait for::

    reducer --(file server of node N is gone)--> coordinator
    coordinator --(ray.wait on N's anchors)--> Ray Core replays N's map tasks
    replayed map task --> files + anchor (new handle) on a live node
    coordinator --(new tables of all inputs, epoch + 1)--> reducer fetches again

The reducers have to ask, rather than the driver resubmit them, because Ray
Core also replays reducers on its own (their node died, or their output was
lost) with the arguments, and so the tables, of their first run.
"""

import asyncio
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, Union, cast

import numpy as np

import ray
from ray._common.constants import RAY_WARN_BLOCKING_GET_INSIDE_ASYNC_ENV_VAR
from ray.data._internal.execution.operators.shuffle_operators.disk_shuffle_runtime import (  # noqa: E501
    ShuffleFileServerAnomalyError,
    ShuffleHandle,
    ShuffleMapOutputLostError,
    _NodeFile,
    _NodeTable,
    _RunFile,
    _RunTable,
    create_file_server,
    handle_from_block,
)
from ray.exceptions import (
    ActorDiedError,
    GetTimeoutError,
    NodeDiedError,
    RayTaskError,
    TaskUnschedulableError,
    WorkerCrashedError,
)
from ray.experimental.locations import get_object_locations
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

logger = logging.getLogger(__name__)

# How long a reduce task waits for new tables before it hands its resources
# back by failing with ``ShuffleRecoveryPendingError``, which Ray retries. The
# wait releases the task's CPUs but not its memory, which the replayed map
# tasks may need.
_REDUCER_WAIT_TIMEOUT_S = 60.0
# How long a node may look alive after its file server was found gone.
_NODE_DEATH_GRACE_S = 30.0
# How long an anchor may stay readable without yielding a handle from a live
# node before recovery gives up on it.
_STALE_ANCHOR_TIMEOUT_S = 60.0
_POLL_INTERVAL_S = 0.5
_PROGRESS_LOG_INTERVAL_S = 60.0

Table = Union[_NodeTable, _RunTable]
# (input index, map id)
_MapKey = Tuple[int, int]


class ShuffleRecoveryError(RuntimeError):
    """Terminal: lost map output cannot be restored."""


class ShuffleRecoveryPendingError(RuntimeError):
    """Raised by a reduce task to be retried by Ray while lost map output is
    still being restored."""


class PublishedTables(NamedTuple):
    """The node (or run) tables of one epoch, one ref per shuffle input."""

    epoch: int
    table_refs: List["ray.ObjectRef"]


@dataclass
class ShuffleInputState:
    """What the coordinator needs to know about one shuffle input."""

    # Ref to the table the input's reducers were given.
    table_ref: "ray.ObjectRef"
    # Per map id: the node holding the task's files, the digest of its records
    # and the ref to its anchor block.
    node_by_map_id: Dict[int, str] = field(default_factory=dict)
    digest_by_map_id: Dict[int, str] = field(default_factory=dict)
    anchor_by_map_id: Dict[int, "ray.ObjectRef"] = field(default_factory=dict)


def _alive_node_ids() -> Set[str]:
    return {node["NodeID"] for node in ray.nodes() if node["Alive"]}


def _replace_map_outputs(
    table: Table, handles: Dict[int, ShuffleHandle], alive: Set[str]
) -> Table:
    """Return ``table`` with the files of dead nodes dropped and the map tasks
    in ``handles`` pointing at their replayed output."""
    tokens = dict(table["committed_token_by_map_id"])
    schema = table["schema"]
    for map_id, handle in handles.items():
        tokens[map_id] = int(handle["attempt_token"])
        if schema is None:
            schema = handle["schema"]
    if "runs" in table:
        table = cast(_RunTable, table)
        runs = [run for run in table["runs"] if run.map_id not in handles]
        runs += [
            _RunFile(h["shuffle_id"], h["node_id"], h["path"], map_id)
            for map_id, h in handles.items()
            if h["run_num_rows"] > 0
        ]
        return _RunTable(
            runs=runs,
            committed_token_by_map_id=tokens,
            schema=schema,
            sort_key=table["sort_key"],
            boundaries=table["boundaries"],
        )
    table = cast(_NodeTable, table)
    sizes_by_node = {
        node: sizes
        for node, sizes in table["sizes_by_node"].items()
        if node.node_id in alive
    }
    for handle in handles.values():
        node = _NodeFile(handle["shuffle_id"], handle["node_id"], handle["path"])
        ends = np.asarray(handle["record_ends"], dtype=np.int64)
        sizes = sizes_by_node.get(node)
        sizes_by_node[node] = ends if sizes is None else np.maximum(sizes, ends)
    return _NodeTable(
        sizes_by_node=sizes_by_node, committed_token_by_map_id=tokens, schema=schema
    )


@ray.remote(num_cpus=0, max_retries=0)
def _read_anchors(anchors: List["ray.ObjectRef"]) -> List[ShuffleHandle]:
    return [handle_from_block(block) for block in ray.get(anchors)]


@ray.remote(  # pyrefly: ignore[no-matching-overload]
    num_cpus=0, max_restarts=0, concurrency_groups={"wait": 1000}
)
class ShuffleRecoveryCoordinator:
    """Restores the map output of lost nodes, one actor per shuffle.

    Created by the ``DiskHashShuffleRegroupOp`` on the driver's node and killed
    in its teardown. Idle unless a reducer reports a missing file server.

    - Every map task returns an anchor block that Ray keeps on the task's node
      only (``handle_to_anchor_block``). Once the node is dead the anchor is a
      lost object, and waiting for it has Ray Core replay the map task, with
      whatever upstream blocks it needs, under the same map id. The restored
      anchor holds the replay's handle.
    - An anchor is read by a task on the node that holds it, never here: Ray
      would take a copy on this node for the surviving anchor when the node
      holding the files dies later, and not replay the task.
    - The new tables of all inputs are published together under the next epoch.
      The tables reducers are submitted with are epoch 0.
    - A replay may write different records if the map task is not
      deterministic. That is harmless while no reducer has emitted output, so
      reducers ask before their first block (``may_emit``). After that it
      would lose or duplicate rows, so recovery fails. Reducers of a shuffle
      too short for this actor to have started by then don't wait for it to
      ask: recovery then treats output as emitted from the beginning.
    """

    def __init__(self):
        # Ray warns about any blocking call in an async actor's process, but the
        # recovery makes them on its own thread.
        os.environ[RAY_WARN_BLOCKING_GET_INSIDE_ASYNC_ENV_VAR] = "0"
        self._started = asyncio.Event()
        self._inputs: List[ShuffleInputState] = []
        self._epoch = 0
        # Epochs from this one on have the same data as the current one.
        self._min_equivalent_epoch = 0
        self._table_refs: List["ray.ObjectRef"] = []
        self._emitted = False
        self._recovery: Optional["asyncio.Task[bool]"] = None
        self._failure: Optional[ShuffleRecoveryError] = None
        # (shuffle_id, node_id) of replayed output -> its file server, or None
        # if that is the regroup operator's. A server dies with its handle.
        self._file_servers: Dict[
            Tuple[str, str], Optional["ray.actor.ActorHandle"]
        ] = {}

    async def start(self, inputs: List[ShuffleInputState], emitted: bool) -> None:
        """Take over the shuffle's state once every map task has finished.

        Args:
            inputs: One entry per shuffle input.
            emitted: Whether output may be emitted without asking: by reducers
                that don't, or by the driver, which answers empty partitions
                from the handles.
        """
        self._inputs = inputs
        self._table_refs = [state.table_ref for state in inputs]
        self._emitted = emitted
        self._started.set()

    async def may_emit(self, epoch: int) -> bool:
        """Whether a reducer that fetched with ``epoch``'s tables may emit its
        output. If not, it must fetch again with newer tables."""
        await self._started.wait()
        if epoch < self._min_equivalent_epoch:
            return False
        self._emitted = True
        return True

    @ray.method(concurrency_group="wait")
    async def newer_tables(
        self, epoch: int, lost_node_id: Optional[str]
    ) -> PublishedTables:
        """Return the current epoch's tables once it is newer than
        ``epoch``, whose tables name ``lost_node_id``, a node the caller found
        without a file server."""
        await self._started.wait()
        deadline = time.monotonic() + _NODE_DEATH_GRACE_S
        while self._epoch <= epoch:
            if self._failure is not None:
                raise self._failure
            if self._recovery is None or self._recovery.done():
                self._recovery = asyncio.ensure_future(self._recover())
            # Shielded: a cancelled reducer must not cancel the recovery the
            # others wait for.
            published = await asyncio.shield(self._recovery)
            if not published and self._failure is None:
                if time.monotonic() > deadline:
                    raise ShuffleFileServerAnomalyError(
                        f"The ShuffleFileServer on node {lost_node_id} is gone "
                        "but the node is alive."
                    )
                await asyncio.sleep(_POLL_INTERVAL_S)
        return PublishedTables(self._epoch, self._table_refs)

    async def _recover(self) -> bool:
        """Restore the output of every map task whose node is dead and publish
        new tables. Return False if no output is lost."""
        loop = asyncio.get_running_loop()
        try:
            restored = await loop.run_in_executor(None, self._restore_lost_outputs)
            if restored is None:
                return False
            handles, table_refs = restored
            # No await from here on: ``may_emit`` must see all of it or nothing.
            changed = [
                (input_index, map_id)
                for (input_index, map_id), handle in handles.items()
                if handle["digest"]
                != self._inputs[input_index].digest_by_map_id[map_id]
            ]
            if changed and self._emitted:
                input_index, map_id = min(changed)
                raise ShuffleRecoveryError(
                    f"A node holding shuffle map output was lost, and "
                    f"{len(changed)} of the {len(handles)} replayed map tasks "
                    f"(e.g. task {map_id} of input {input_index}) wrote different "
                    "data than the first time. Some reduce tasks have already "
                    "used the original data, so continuing could lose or "
                    "duplicate rows. Make the reads and functions before the "
                    "shuffle deterministic, or materialize their output first."
                )
            for (input_index, map_id), handle in handles.items():
                state = self._inputs[input_index]
                state.node_by_map_id[map_id] = handle["node_id"]
                state.digest_by_map_id[map_id] = handle["digest"]
            self._table_refs = table_refs
            self._epoch += 1
            if changed:
                self._min_equivalent_epoch = self._epoch
            logger.info(
                f"Restored the output of {len(handles)} shuffle map task(s) lost "
                f"with their nodes (epoch {self._epoch})."
            )
            return True
        except Exception as e:
            if not isinstance(e, ShuffleRecoveryError):
                cause = e.cause if isinstance(e, RayTaskError) else e
                e = ShuffleRecoveryError(
                    "Could not restore shuffle map output lost with its node: "
                    f"{type(cause).__name__}: {cause}"
                )
            self._failure = e
            return False

    def _restore_lost_outputs(
        self,
    ) -> Optional[Tuple[Dict[_MapKey, ShuffleHandle], List["ray.ObjectRef"]]]:
        """Have every lost map task replayed. Return the replays' handles and
        refs to the tables with their files, or None if nothing is lost.

        Blocks, so it runs off the event loop. It only reads the actor's
        state, which nothing else changes while a recovery runs.
        """
        handles: Dict[_MapKey, ShuffleHandle] = {}
        while True:
            alive = _alive_node_ids()
            lost = []
            for input_index, state in enumerate(self._inputs):
                for map_id, node_id in state.node_by_map_id.items():
                    handle = handles.get((input_index, map_id))
                    if handle is not None:
                        node_id = handle["node_id"]
                    if node_id not in alive:
                        lost.append((input_index, map_id))
            if not lost:
                break
            logger.warning(
                f"Replaying {len(lost)} shuffle map task(s) whose output was lost "
                "with their nodes."
            )
            handles.update(self._replay(lost))
        if not handles:
            return None

        for handle in handles.values():
            self._ensure_file_server(handle["shuffle_id"], handle["node_id"])
        table_refs = []
        for input_index, table_ref in enumerate(self._table_refs):
            replaced = {m: h for (i, m), h in handles.items() if i == input_index}
            if replaced:
                table = _replace_map_outputs(ray.get(table_ref), replaced, alive)
                table_ref = ray.put(table)
            table_refs.append(table_ref)
        return handles, table_refs

    def _ensure_file_server(self, shuffle_id: str, node_id: str) -> None:
        key = (shuffle_id, node_id)
        if key in self._file_servers:
            return
        try:
            self._file_servers[key] = create_file_server(shuffle_id, node_id)
        except ValueError:
            # The name is taken: the regroup operator serves this node.
            self._file_servers[key] = None

    def _replay(self, lost: List[_MapKey]) -> Dict[_MapKey, ShuffleHandle]:
        """Wait for the anchors of the ``lost`` map tasks to be restored and
        return the handles in them."""
        key_by_anchor: Dict["ray.ObjectRef", _MapKey] = {}
        for input_index, map_id in lost:
            anchor = self._inputs[input_index].anchor_by_map_id.get(map_id)
            if anchor is None:
                raise ShuffleRecoveryError(
                    f"Map task {map_id} of input {input_index} has no anchor."
                )
            key_by_anchor[anchor] = (input_index, map_id)

        handles: Dict[_MapKey, ShuffleHandle] = {}
        # Anchors that are readable but useless so far, and since when.
        stale_since: Dict["ray.ObjectRef", float] = {}
        last_log = time.monotonic()
        while key_by_anchor:
            # Not fetching still has the owner restore a lost object.
            ready, _ = ray.wait(
                list(key_by_anchor),
                num_returns=len(key_by_anchor),
                timeout=_POLL_INTERVAL_S,
                fetch_local=False,
            )
            now = time.monotonic()
            for anchor, handle in self._read_where_stored(ready).items():
                if handle is not None:
                    handles[key_by_anchor.pop(anchor)] = handle
                    stale_since.pop(anchor, None)
                elif now - stale_since.setdefault(anchor, now) > (
                    _STALE_ANCHOR_TIMEOUT_S
                ):
                    # A failed replay stores its error as the anchor's value,
                    # which this raises.
                    ray.get(anchor, timeout=_STALE_ANCHOR_TIMEOUT_S)
                    raise ShuffleRecoveryError(
                        f"Map task {key_by_anchor[anchor]} was not replayed "
                        "although its files are lost."
                    )
            if key_by_anchor and now - last_log > _PROGRESS_LOG_INTERVAL_S:
                last_log = now
                logger.warning(
                    f"Still waiting for {len(key_by_anchor)} of {len(lost)} "
                    "replayed shuffle map task(s)."
                )
            if ready:
                time.sleep(_POLL_INTERVAL_S)
        return handles

    def _read_where_stored(
        self, anchors: List["ray.ObjectRef"]
    ) -> Dict["ray.ObjectRef", Optional[ShuffleHandle]]:
        """Read each anchor on the node that stores it. None for an anchor that
        is on no live node or still holds a handle whose files are lost."""
        out: Dict["ray.ObjectRef", Optional[ShuffleHandle]] = dict.fromkeys(anchors)
        if not anchors:
            return out
        alive = _alive_node_ids()
        anchors_by_node: Dict[str, List["ray.ObjectRef"]] = defaultdict(list)
        locations = get_object_locations(anchors)
        for anchor in anchors:
            nodes = alive.intersection(locations[anchor]["node_ids"])
            if nodes:
                anchors_by_node[min(nodes)].append(anchor)
        reads = [
            (
                node_anchors,
                _read_anchors.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id, soft=False
                    )
                ).remote(node_anchors),
            )
            for node_id, node_anchors in anchors_by_node.items()
        ]
        for node_anchors, read in reads:
            try:
                handles = ray.get(read)
            except (NodeDiedError, TaskUnschedulableError, WorkerCrashedError):
                # That node died too. Its anchors get restored elsewhere.
                continue
            for anchor, handle in zip(node_anchors, handles):
                if handle["node_id"] in alive:
                    out[anchor] = handle
        return out


def create_recovery_coordinator() -> "ray.actor.ActorHandle":
    """Start a shuffle's coordinator on this (the driver's) node."""
    node_id = ray.get_runtime_context().get_node_id()
    return ShuffleRecoveryCoordinator.options(  # pyrefly: ignore[missing-attribute]
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False),
    ).remote()


# ------------------------------------------------------------- reduce task side
def _call_coordinator(ref: "ray.ObjectRef", timeout: Optional[float] = None) -> Any:
    try:
        return ray.get(ref, timeout=timeout)
    except ActorDiedError as e:
        raise ShuffleRecoveryError(
            f"The shuffle's recovery coordinator is dead: {e}"
        ) from e


def may_emit(coordinator: "ray.actor.ActorHandle", epoch: int) -> bool:
    """See ``ShuffleRecoveryCoordinator.may_emit``."""
    return _call_coordinator(coordinator.may_emit.remote(epoch))


def wait_for_newer_tables(
    coordinator: "ray.actor.ActorHandle",
    epoch: int,
    lost: Optional[ShuffleMapOutputLostError] = None,
) -> Tuple[int, List[Table]]:
    """Return an epoch newer than ``epoch`` and its tables, one per input.

    Raises ``ShuffleRecoveryPendingError``, for Ray to retry the reduce task,
    if they take longer than ``_REDUCER_WAIT_TIMEOUT_S``.
    """
    ref = coordinator.newer_tables.remote(epoch, lost.node_id if lost else None)
    try:
        published: PublishedTables = _call_coordinator(ref, _REDUCER_WAIT_TIMEOUT_S)
    except GetTimeoutError as e:
        raise ShuffleRecoveryPendingError(
            "Lost shuffle map output is still being restored."
        ) from e
    return published.epoch, ray.get(published.table_refs)
