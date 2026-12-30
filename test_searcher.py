import unittest

from src.searcher import _rearrange_and_dedup, bing_format_results


class RetrievalDedupTest(unittest.TestCase):
    def test_empty_snippets_keep_distinct_urls_across_queries(self):
        first = bing_format_results([{"url": "a"}, {"url": "b", "snippet": "   "}])
        second = bing_format_results([{"url": "a"}, {"url": "c", "snippet": "news"}])
        results = _rearrange_and_dedup([first, second])
        self.assertEqual([doc["url"] for doc in results], ["a", "b", "c"])

    def test_repeated_snippets_still_collapse(self):
        docs = [{"url": "a", "snippet": "same news"}, {"url": "b", "snippet": "samenews"}]
        self.assertEqual(_rearrange_and_dedup([docs]), docs[:1])
