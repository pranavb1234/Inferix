"""Allocates, shares, and gathers reusable KV pages for active requests."""

from threading import Lock
from typing import Any, Optional


class PagePool:
    def __init__(self, page_size: int, capacity: int) -> None:
        self.page_size = page_size
        self.capacity = capacity
        self._pages: list[Any] = []
        self._allocated = 0
        self._reserved = 0
        self._page_bytes = 0
        self._free: list[int] = []
        self._extra_owners: dict[int, int] = {}
        self._peak_live = 0
        self._lock = Lock()

    def _allocate(self, layers: list) -> int:
        with self._lock:
            if self._free:
                page = self._free.pop()
            else:
                if self._allocated == self.capacity:
                    raise RuntimeError("KV page pool exhausted")
                page = self._allocated
                if page == self._reserved:
                    self._grow(layers)
                self._allocated += 1
            self._peak_live = max(self._peak_live, self._allocated - len(self._free))
            return page

    def _grow(self, layers: list) -> None:
        keys = layers[0].keys
        page = keys.new_empty((len(layers), 2, keys.shape[1], self.page_size, keys.shape[-1]))
        self._pages.append(page)
        self._reserved += 1
        self._page_bytes = page.numel() * page.element_size()

    def _page(self, page: int) -> Any:
        return self._pages[page]

    def write(
        self, table: list[int], offset: int, layers: list, row: int, count: int,
        *, source_end: Optional[int] = None,
    ) -> None:
        """Append count tokens ending at source_end, which defaults to the cache end."""
        end = layers[0].keys.shape[-2] if source_end is None else source_end
        source = end - count
        while count:
            page_index, slot = divmod(offset, self.page_size)
            if page_index == len(table):
                table.append(self._allocate(layers))
            block = self._page(table[page_index])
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
        example = self._page(tables[0][0])
        width = max(lengths)
        shape = (len(tables), 2, example.shape[2], width, example.shape[-1])
        packed = example.new_zeros(shape)
        for row, (table, length) in enumerate(zip(tables, lengths)):
            offset = width - length
            for page in table:
                count = min(length, self.page_size)
                packed[row, :, :, offset : offset + count, :].copy_(
                    self._page(page)[layer, :, :, :count, :]
                )
                offset += count
                length -= count
        return packed[:, 0], packed[:, 1]

    def pack_layers(self, tables: list[list[int]], lengths: list[int], layers: int):
        for layer in range(layers):
            yield self.pack_layer(tables, lengths, layer)

    def retain(self, pages: list[int]) -> None:
        """Pin immutable pages for an additional owner."""
        with self._lock:
            for page in pages:
                self._extra_owners[page] = self._extra_owners.get(page, 0) + 1

    def release(self, table: list[int]) -> None:
        with self._lock:
            for page in table:
                owners = self._extra_owners.get(page, 0)
                if owners == 0:
                    self._free.append(page)
                elif owners == 1:
                    del self._extra_owners[page]
                else:
                    self._extra_owners[page] = owners - 1
            table.clear()

    @property
    def available_pages(self) -> int:
        with self._lock:
            return self.capacity - self._allocated + len(self._free)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "page_size_tokens": self.page_size,
                "capacity_pages": self.capacity,
                "reserved_pages": self._reserved,
                "live_pages": self._allocated - len(self._free),
                "peak_live_pages": self._peak_live,
                "reserved_bytes": self._reserved * self._page_bytes,
            }


class IndexedPagePool(PagePool):
    """Store pages in a token-major slab and gather one layer at a time."""

    def __init__(self, page_size: int, capacity: int) -> None:
        super().__init__(page_size, capacity)
        self._slab = None

    def _grow(self, layers: list) -> None:
        keys = layers[0].keys
        reserved = min(self.capacity, self._reserved + max(4, self._reserved // 4))
        # Slot zero is an initialized padding token. Page IDs remain stable when
        # the slab grows, and uninitialized slots are never present in the index.
        slots = reserved * self.page_size + 1
        slab = keys.new_empty((len(layers), slots, 2, keys.shape[1], keys.shape[-1]))
        if self._slab is None:
            slab[:, 0].zero_()
        else:
            slab[:, : self._slab.shape[1]].copy_(self._slab)
        self._slab = slab
        self._reserved = reserved
        self._page_bytes = len(layers) * 2 * keys.shape[1] * keys.shape[-1]
        self._page_bytes *= self.page_size * keys.element_size()

    def _page(self, page: int) -> Any:
        start = 1 + page * self.page_size
        block = self._slab[:, start : start + self.page_size]
        return block.permute(0, 2, 3, 1, 4)

    def pack_layers(self, tables: list[list[int]], lengths: list[int], layers: int):
        import torch

        width = max(lengths)
        indices = []
        for table, length in zip(tables, lengths):
            indices.extend([0] * (width - length))
            for page in table:
                start = 1 + page * self.page_size
                count = min(length, self.page_size)
                indices.extend(range(start, start + count))
                length -= count
        index = torch.tensor(indices, dtype=torch.long, device=self._slab.device)
        batch = len(tables)
        for layer in range(layers):
            packed = self._slab[layer].index_select(0, index)
            packed = packed.unflatten(0, (batch, width)).permute(0, 2, 3, 1, 4)
            yield packed[:, 0], packed[:, 1]

    def stats(self) -> dict[str, int]:
        stats = super().stats()
        if stats["reserved_pages"]:
            stats["reserved_bytes"] += self._page_bytes // self.page_size
        return stats


class MetalPagePool(IndexedPagePool):
    """Use a slab for direct Metal decode and copy gather for prefill."""

    pack_layers = PagePool.pack_layers

    def __init__(self, page_size: int, capacity: int) -> None:
        if page_size != 16:
            raise ValueError("Direct Metal attention requires 16-token pages")
        super().__init__(page_size, capacity)

    def decode_cache(self, tables, lengths, config):
        from inferix.backends.metal_attention import MetalPagedDecode

        return MetalPagedDecode(
            self._slab, tables, lengths, config.num_attention_heads, config.num_key_value_heads,
        )
