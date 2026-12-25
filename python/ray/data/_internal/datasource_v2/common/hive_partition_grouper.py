from typing import Dict, List, Optional, Tuple

import pyarrow as pa

from ray.data._internal.datasource_v2.interfaces.file_manifest import (
    PATH_COLUMN_NAME,
    FileChunk,
    FileManifest,
    sum_peak_decoded_memory_bytes,
)
from ray.data._internal.datasource_v2.interfaces.file_partitioner import (
    FilePartitioner,
)
from ray.data._internal.util import MiB
from ray.data.block import CONSUMER_MEMORY_BYTES_METADATA_KEY
from ray.data.datasource.partitioning import Partitioning, PathPartitionParser

# A read task holds its whole group, plus a copy as the ops fused into it convert
# or filter that group.
_MEMORY_PER_GROUP_BYTE = 2


def _nulls_first(
    key: Tuple[Tuple[str, object], ...]
) -> Tuple[Tuple[str, bool, object], ...]:
    """Sort key for group keys whose values may be ``None`` (a null partition).

    ``None`` never meets a typed value: the flag decides the order, and two ``None``
    values compare equal, so the value is only compared when both are set.
    """
    return tuple((name, value is not None, value) for name, value in key)


class HivePartitionGrouper(FilePartitioner):
    """Emits one manifest per distinct hive key tuple, so each key is one read unit.

    Keys are parsed from each listing row's path. Groups are emitted in sorted
    key order and rows within a group are sorted by path, so the output does
    not depend on listing order. Listing must see every file, so this
    partitioner requires global input.

    With ``group_keys``, rows are grouped by those keys only, and a row whose
    path lacks one of them is an error. Without it, rows are grouped by every
    hive key. If no path carries a hive key, there is nothing to group by, so
    the rows go to ``fallback`` instead (when given), and this partitioner
    passes them through.

    With ``group_keys``, a read task holds its whole group in memory. Each group
    requests memory for its size, and one over ``max_group_bytes`` is an error.
    Sizes are the decoded sizes the listing estimated for the columns read, or a
    file's size on disk when there is no estimate.
    """

    def __init__(
        self,
        partitioning: Partitioning,
        fallback: Optional[FilePartitioner] = None,
        group_keys: Optional[Tuple[str, ...]] = None,
        max_group_bytes: Optional[int] = None,
    ):
        if group_keys is not None:
            if not group_keys:
                raise ValueError("group_keys must name at least one hive key")
            if partitioning.field_names is not None:
                unknown = set(group_keys) - set(partitioning.field_names)
                if unknown:
                    raise ValueError(
                        f"group_keys {sorted(unknown)} are not hive keys of the "
                        f"dataset ({partitioning.field_names})"
                    )
        self._parser = PathPartitionParser(partitioning)
        self._fallback = None if group_keys is not None else fallback
        self._group_keys = group_keys
        self._max_group_bytes = max_group_bytes
        self._tables: List[pa.Table] = []
        self._groups: List[FileManifest] = []
        self._fallback_used = False

    @property
    def requires_global_input(self) -> bool:
        return True

    def add_input(self, input_manifest: FileManifest) -> None:
        block = input_manifest.as_block()
        assert isinstance(block, pa.Table)
        self._tables.append(block)

    def has_partition(self) -> bool:
        if self._fallback_used:
            return self._fallback.has_partition()
        return len(self._groups) > 0

    def next_partition(self) -> FileManifest:
        if self._fallback_used:
            return self._fallback.next_partition()
        return self._groups.pop(0)

    def finalize(self) -> None:
        if not self._tables:
            return
        table = pa.concat_tables(self._tables)
        self._tables = []

        paths = table.column(PATH_COLUMN_NAME).to_pylist()
        rows_by_key: Dict[Tuple[Tuple[str, str], ...], List[int]] = {}
        for index, path in enumerate(paths):
            key = self._key_of(str(path))
            rows_by_key.setdefault(key, []).append(index)

        if self._fallback is not None and all(len(key) == 0 for key in rows_by_key):
            self._fallback_used = True
            self._fallback.add_input(FileManifest(table))
            self._fallback.finalize()
            return

        for key in sorted(rows_by_key, key=_nulls_first):
            rows = sorted(rows_by_key[key], key=lambda i: paths[i])
            group = FileManifest(table.take(rows))
            if self._group_keys is not None:
                group = self._check_and_request_memory(key, group)
            self._groups.append(group)

    def _check_and_request_memory(
        self, key: Tuple[Tuple[str, object], ...], group: FileManifest
    ) -> FileManifest:
        """Reject ``group`` if it is too large for one task, else return it with
        its read task's memory estimate."""
        chunks = [
            None if metadata is None else FileChunk.from_metadata(metadata)
            for metadata in group.file_chunk_metadatas
        ]
        # A chunk answered from metadata (a count) is never read.
        size_bytes = sum(
            (file_size or 0) if chunk is None else chunk.size_bytes
            for chunk, file_size in zip(chunks, group.known_file_sizes)
            if chunk is None or chunk.needs_read
        )
        if self._max_group_bytes is not None and size_bytes > self._max_group_bytes:
            name = "/".join(f"{k}={v}" for k, v in key)
            raise ValueError(
                f"Partition {name} is about {size_bytes / MiB:,.0f} MiB in memory, "
                "over the limit of "
                f"{self._max_group_bytes / MiB:,.0f} MiB for a group-by that reads "
                "each hive partition in one task. Set "
                "`DataContext.enable_hive_key_read_grouping = False` to shuffle "
                "instead. If your workers have the memory, raise "
                "`DataContext.hive_key_read_grouping_max_group_bytes` and pass "
                "`memory` to the read."
            )

        memory = size_bytes * _MEMORY_PER_GROUP_BYTE
        if None not in chunks:
            memory = max(memory, sum_peak_decoded_memory_bytes(chunks) or 0)
        table = group.as_block()
        return FileManifest(
            table.replace_schema_metadata(
                {
                    **(table.schema.metadata or {}),
                    CONSUMER_MEMORY_BYTES_METADATA_KEY: str(memory).encode(),
                }
            )
        )

    def _key_of(self, path: str) -> Tuple[Tuple[str, str], ...]:
        values = self._parser(path)
        if self._group_keys is None:
            return tuple(sorted(values.items()))
        missing = [k for k in self._group_keys if k not in values]
        if missing:
            raise ValueError(
                f"Path {path!r} has no hive value for group key(s) {missing}"
            )
        return tuple((k, values[k]) for k in self._group_keys)
