import unittest
from unittest.mock import patch

from src import questioner, timeline_generator


class EmptyContextTest(unittest.TestCase):
    @patch.object(timeline_generator, "query_model")
    def test_no_new_evidence_produces_no_events(self, query):
        self.assertEqual(timeline_generator.generate_timeline("model", "topic", []), [])
        query.assert_not_called()

    def test_question_prompt_can_bootstrap_retrieval(self):
        prompt = questioner._build_raw_prompt("topic", docs=[], questions=["when?"])
        self.assertIn("topic", prompt)
        self.assertIn("when?", prompt)
