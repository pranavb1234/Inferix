"""An LRU of complete prompt KV pages, keyed by exact token prefixes."""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from inferix.paged_cache import PagePool

BlockKey = tuple[int, tuple[int, ...]]


@dataclass
class Entry:
    node: int
    page: int
    parent: Optional["Entry"]
    children: int = 0


class PrefixCache:
    """Owns one reference per stored page. The inference worker owns all mutations."""

    def __init__(self, pool: PagePool, capacity: int) -> None:
        self.pool = pool
        self.capacity = capacity
        self.entries: OrderedDict[BlockKey, Entry] = OrderedDict()
        self.next_node = 1
        self.lookups = self.hits = self.cached_tokens = self.evictions = 0
        self._stats = {}
        self._publish()

    def acquire(self, tokens: list[int]) -> list[int]:
        """Pin the longest prefix, leaving at least one prompt token for logits."""
        size = self.pool.page_size
        parent_id = 0
        pages = []
        for start in range(0, len(tokens) - size, size):
            key = (parent_id, tuple(tokens[start : start + size]))
            entry = self.entries.get(key)
            if entry is None:
                break
            self.entries.move_to_end(key)
            pages.append(entry.page)
            parent_id = entry.node
        self.pool.retain(pages)
        self.lookups += 1
        self.hits += bool(pages)
        self.cached_tokens += len(pages) * size
        self._publish()
        return pages

    def remember(self, tokens: list[int], pages: list[int]) -> None:
        size = self.pool.page_size
        parent = None
        full_pages = min(len(tokens) // size, self.capacity)
        for index, page in enumerate(pages[:full_pages]):
            start = index * size
            key = (parent.node if parent else 0, tuple(tokens[start : start + size]))
            entry = self.entries.get(key)
            if entry is None:
                self.pool.retain([page])
                entry = Entry(self.next_node, page, parent)
                self.next_node += 1
                self.entries[key] = entry
                if parent is not None:
                    parent.children += 1
            self.entries.move_to_end(key)
            parent = entry
        while len(self.entries) > self.capacity:
            self._evict_leaf()
        self._publish()

    def _evict_leaf(self) -> None:
        # Removing a leaf preserves every other stored path. An active request
        # can keep using the page through its independently retained reference.
        key = next(key for key, entry in self.entries.items() if entry.children == 0)
        entry = self.entries.pop(key)
        if entry.parent is not None:
            entry.parent.children -= 1
        self.pool.release([entry.page])
        self.evictions += 1

    def make_room(self, pages: int) -> None:
        """Evict retained prefixes as needed to make space for live requests."""
        if self.entries and pages > self.pool.available_pages:
            while self.entries and pages > self.pool.available_pages:
                self._evict_leaf()
            self._publish()

    def close(self) -> None:
        self.pool.release([entry.page for entry in self.entries.values()])
        self.entries.clear()
        self._publish()

    def _publish(self) -> None:
        self._stats = {
            "capacity_pages": self.capacity,
            "retained_pages": len(self.entries),
            "lookups": self.lookups,
            "hits": self.hits,
            "cached_prompt_tokens": self.cached_tokens,
            "evictions": self.evictions,
        }

    def stats(self) -> dict[str, int]:
        return self._stats.copy()
