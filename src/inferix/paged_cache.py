"""A bounded pool of reusable KV pages, owned by the inference worker."""

from threading import Lock
from typing import Any


class PagePool:
    def __init__(self, page_size: int, capacity: int) -> None:
        self.page_size = page_size
        self.capacity = capacity
        self._pages: list[Any] = []
        self._free: list[int] = []
        self._peak_live = 0
        self._lock = Lock()

    def _allocate(self, layers: list) -> int:
        with self._lock:
            if self._free:
                page = self._free.pop()
            else:
                if len(self._pages) == self.capacity:
                    raise RuntimeError("KV page pool exhausted")
                keys = layers[0].keys
                page = len(self._pages)
                self._pages.append(
                    keys.new_empty(
                        (len(layers), 2, keys.shape[1], self.page_size, keys.shape[-1])
                    )
                )
            self._peak_live = max(self._peak_live, len(self._pages) - len(self._free))
            return page

    def write(self, table: list[int], offset: int, layers: list, row: int, count: int) -> None:
        """Append the last count tokens of a model cache to one sequence."""
        source = layers[0].keys.shape[-2] - count
        while count:
            page_index, slot = divmod(offset, self.page_size)
            if page_index == len(table):
                table.append(self._allocate(layers))
            block = self._pages[table[page_index]]
            length = min(count, self.page_size - slot)
            for index, layer in enumerate(layers):
                block[index, 0, :, slot : slot + length, :].copy_(
                    layer.keys[row, :, source : source + length, :]
                )
                block[index, 1, :, slot : slot + length, :].copy_(
                    layer.values[row, :, source : source + length, :]
                )
            source += length
            offset += length
            count -= length

    def pack_layer(self, tables: list[list[int]], lengths: list[int], layer: int) -> tuple:
        """Gather live tokens into left-padded tensors for the stock attention path."""
        example = self._pages[tables[0][0]]
        width = max(lengths)
        shape = (len(tables), 2, example.shape[2], width, example.shape[-1])
        packed = example.new_zeros(shape)
        for row, (table, length) in enumerate(zip(tables, lengths)):
            offset = width - length
            for page in table:
                count = min(length, self.page_size)
                packed[row, :, :, offset : offset + count, :].copy_(
                    self._pages[page][layer, :, :, :count, :]
                )
                offset += count
                length -= count
        return packed[:, 0], packed[:, 1]

    def release(self, table: list[int]) -> None:
        with self._lock:
            self._free.extend(table)
            table.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            reserved = len(self._pages)
            page_bytes = self._pages[0].numel() * self._pages[0].element_size() if reserved else 0
            return {
                "page_size_tokens": self.page_size,
                "capacity_pages": self.capacity,
                "reserved_pages": reserved,
                "live_pages": reserved - len(self._free),
                "peak_live_pages": self._peak_live,
                "reserved_bytes": reserved * page_bytes,
            }
