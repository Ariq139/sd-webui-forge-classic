"""Regression contracts for adaptive native conditioning and VAE tile groups."""
import unittest
from types import SimpleNamespace

import torch

from backend.text_processing.native_prompt_batch import (
    context_length_ok, encode_equal_length, largest_group,
)
from backend.text_processing.cache_budget import cache_capacity
from backend.text_processing.token_cache import RawTokenCache, token_key
from backend.text_processing.prefix_reuse import complete_prefix_sources
from backend.vae.tiling.vae_tile_policy import (
    consecutive_tile_groups, decode_group_outputs, tile_group_capacity,
)
from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure


class AdaptiveConditioningTests(unittest.TestCase):
    def test_group_limit_and_context_length(self):
        self.assertEqual(largest_group(24, lambda n: n <= 17), 17)
        self.assertEqual(largest_group(20, lambda n: False), 1)
        cfg = SimpleNamespace(max_position_embeddings=16384)
        self.assertTrue(context_length_ok(cfg, 8192))
        self.assertFalse(context_length_ok(cfg, 16385))

    def test_retry_does_not_replay_committed_rows(self):
        attempts, committed, cleanups = [], [], []
        names = list(range(20))

        def run(group):
            attempts.append(tuple(group))
            if len(group) > 5:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return torch.tensor(group)

        encode_equal_length(
            names, fits=lambda n: True, run=run,
            commit=lambda group, rows: committed.extend(rows.tolist()),
            device=torch.device("cuda:0"), cleanup=lambda: cleanups.append(True))
        self.assertEqual(committed, names)
        self.assertEqual([len(group) for group in attempts], [20, 10, 5, 5, 5, 5])
        self.assertEqual(len(cleanups), 2)

    def test_fatal_failure_never_authorizes_retry(self):
        def run(group):
            raise torch.OutOfMemoryError("CUDA illegal memory access")

        with self.assertRaises(torch.OutOfMemoryError):
            encode_equal_length(
                [0, 1], fits=lambda n: True, run=run,
                commit=lambda *args: self.fail("unexpected commit"),
                device=torch.device("cuda:0"),
                cleanup=lambda: self.fail("unexpected retry"))

    def test_nested_prefixes_and_ties(self):
        rows = {"a": [1], "ab": [1, 2], "abc": [1, 2, 3],
                "abd": [1, 2, 4], "duplicate": [1], "bad": [9]}
        rows.update({str(i): [i + 20] for i in range(12)})
        sources = complete_prefix_sources(rows, special_tokens=(9,))
        self.assertEqual(sources, {"a": "abc", "ab": "abc", "duplicate": "abc"})

    def test_host_capacity_and_token_key(self):
        gib = 1024**3
        self.assertEqual(cache_capacity(16*gib, 8*gib), 64*1024**2)
        self.assertEqual(cache_capacity(64*gib, 32*gib), 256*1024**2)
        self.assertEqual(cache_capacity(16*gib, 1), 0)
        chunks = [[(n, 1.0) for n in range(5000)]]
        self.assertIsNotNone(token_key(chunks, max_bytes=2*1024**2))
        self.assertIsNone(token_key(chunks, max_bytes=1024))

    def test_byte_cache_independent_outputs_and_entries(self):
        cache = RawTokenCache(max_bytes=2*1024**2)
        cache.select("encoder")
        for i in range(40):
            cache.put((i,), (torch.tensor([float(i)]), None))
        self.assertEqual(len(cache.entries), 40)
        value = cache.get((0,))[0]
        value.add_(10)
        self.assertEqual(cache.get((0,))[0].item(), 0)
        cache.trim(0)
        self.assertEqual(cache.used, 0)
        self.assertFalse(cache.entries)


class AdaptiveVAETests(unittest.TestCase):
    def test_tile_group_order_and_shape(self):
        tiles = [(torch.full((1, 1, 2 if i < 5 else 3, 2), i), [i])
                 for i in range(9)]
        groups = list(consecutive_tile_groups(tiles, max_group=lambda t: 4))
        self.assertEqual([len(g) for g in groups], [4, 1, 4])
        self.assertEqual([pos[0] for g in groups for _, pos in g], list(range(9)))
        self.assertEqual(tile_group_capacity(1000, 100, margin=100), 9)
        self.assertEqual(tile_group_capacity(1000, 100, margin=100,
                                             host_free=250, host_per_tile=100), 2)

    def test_failed_group_reduces_before_stitching(self):
        tiles = [(torch.full((1, 1, 2, 2), i), [i]) for i in range(8)]
        attempts, limits = [], []

        def decode(batch):
            attempts.append(len(batch))
            if len(batch) > 2:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return batch + 1

        rows = list(decode_group_outputs(
            tiles, decode, "cpu", torch.device("cuda:0"), lambda: None,
            on_reduce=limits.append))
        self.assertEqual([r[0, 0, 0, 0].item() for r in rows], list(range(1, 9)))
        self.assertEqual(attempts, [8, 4, 2, 2, 2, 2])
        self.assertEqual(limits, [4, 2])

    def test_device_oom_is_not_optional_cpu_cache_failure(self):
        self.assertFalse(is_cpu_cache_allocation_failure(
            torch.OutOfMemoryError("CUDA out of memory")))
        self.assertFalse(is_cpu_cache_allocation_failure(
            torch.OutOfMemoryError("CUDA illegal memory access")))
        self.assertTrue(is_cpu_cache_allocation_failure(MemoryError()))
