from types import SimpleNamespace

import pytest

from inferix.cache.paged_cache import IndexedPagePool, PagePool


def test_indexed_gather_matches_copy_after_growth_and_reuse():
    torch = pytest.importorskip("torch")
    pools = [PagePool(4, 16), IndexedPagePool(4, 16)]
    tables = [[[], [], []] for _ in pools]
    layers = [
        SimpleNamespace(keys=tensor, values=-tensor)
        for tensor in [torch.arange(3 * 2 * 21 * 2).reshape(3, 2, 21, 2).float() + i
                       for i in (1, 4)]
    ]
    lengths = [9, 21, 2]
    for pool, table in zip(pools, tables):
        pool.write(table[0], 0, layers, 0, lengths[0])
        pool.write(table[1], 0, layers, 1, lengths[1])
        # Reuse released page IDs in a shorter sequence, leaving stale tails.
        pool.release(table[0])
        pool.write(table[2], 0, layers, 2, lengths[2])
        assert pool.stats()["live_pages"] == 7

    gathered = [
        list(pool.pack_layers(table[1:], lengths[1:], len(layers)))
        for pool, table in zip(pools, tables)
    ]
    for expected, actual in zip(*gathered):
        for expected_tensor, actual_tensor in zip(expected, actual):
            torch.testing.assert_close(expected_tensor, actual_tensor, rtol=0, atol=0)
