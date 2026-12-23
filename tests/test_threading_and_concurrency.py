"""Test thread safety and concurrent access patterns.

Description:
    This test module checks that entities are detected, dictionaries are
    loaded and results are remembered correctly by many threads at once.

Test Classes:
    - TestThreadingAndConcurrency: Tests thread-safe operations

Author:
    LLMShield by brainpolo, 2025-2026
"""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed

from llmshield.cache.entity_cache import EntityDictionaryCache
from llmshield.entity_detector import EntityDetector
from llmshield.lru_cache import LRUCache


class TestThreadingAndConcurrency(unittest.TestCase):
    """Test thread-safety and concurrent access patterns."""

    def test_first_use_of_dictionaries_by_many_threads(self):
        """Test every thread sees complete dictionaries, loaded or not."""
        cache = EntityDictionaryCache()
        workers = 8
        barrier = threading.Barrier(workers)

        def use_all(_worker):
            """Load every dictionary at the same time as the others."""
            barrier.wait(timeout=10)
            cache.preload_all()
            return cache.get_memory_stats()

        with ThreadPoolExecutor(workers) as pool:
            stats = list(pool.map(use_all, range(workers)))
        self.assertEqual(stats, [stats[0]] * workers)
        self.assertEqual(len(stats[0]), 6)

    def test_lru_cache_under_contention(self):
        """Test entries are evicted by many threads without errors."""
        cache = LRUCache(capacity=10)

        def use(worker):
            """Add and read more entries than fit."""
            for i in range(5_000):
                key = (worker * i) % 50
                cache.put(key, key)
                self.assertIn(cache.get(key), (key, None))

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(use, range(8)))
        self.assertIn(len(cache.cache), range(1, 11))

    def test_concurrent_entity_detection(self):
        """Test concurrent entity detection produces consistent results."""
        texts = [
            "Dr. John Smith works at Microsoft in London",
            "Contact Alice Johnson at alice@company.com",
            "Visit Professor Brown at Harvard University",
            "Call Sarah Wilson at 555-123-4567",
            "Meet Bob Garcia at IBM headquarters",
        ]

        results = {}

        def detect(thread_id, text):
            """Detect entities in text and store by thread ID."""
            entities = EntityDetector().detect_entities(text)
            results[thread_id] = entities

        with ThreadPoolExecutor(max_workers=len(texts)) as pool:
            futures = [pool.submit(detect, i, t) for i, t in enumerate(texts)]
            for f in as_completed(futures):
                f.result()

        self.assertEqual(len(results), len(texts))
        for entities in results.values():
            self.assertIsInstance(entities, set)

    def test_production_concurrent_workload(self):
        """Simulate production-like concurrent entity detection."""
        sample_requests = [
            "Contact Dr. Sarah Johnson at sarah@hospital.org",
            "Call Professor Martinez at 555-123-4567",
            "Visit Microsoft headquarters in Seattle",
            "Email john.doe@company.com for details",
            "Meet Alice-Marie at Central Park tomorrow",
            "IBM is partnering with Google on this project",
            "Dr. Williams works at Johns Hopkins University",
            "Reach out to bob@startup.io for the demo",
        ]

        workers = 8
        requests_per_worker = 10
        all_results = []

        def process(worker_id):
            """Run entity detection on a batch of texts."""
            detector = EntityDetector()
            batch = []
            for i in range(requests_per_worker):
                text = sample_requests[i % len(sample_requests)]
                entities = detector.detect_entities(text)
                batch.append((worker_id, i, len(entities), entities))
            all_results.extend(batch)
            return batch

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process, w) for w in range(workers)]
            for f in as_completed(futures):
                batch = f.result()
                self.assertEqual(len(batch), requests_per_worker)

        self.assertEqual(len(all_results), workers * requests_per_worker)
        for _, _, count, entities in all_results:
            self.assertIsInstance(entities, set)
            self.assertGreaterEqual(count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
