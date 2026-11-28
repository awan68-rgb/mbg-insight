import json
import unittest
from unittest.mock import Mock, patch

from persistence import SupabaseStore


class SupabaseStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SupabaseStore("https://example.supabase.co", "test-anon-key")

    @patch("persistence.urlopen")
    def test_save_analyses_posts_serialized_predictions(self, urlopen_mock):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b""
        urlopen_mock.return_value = response
        record = {
            "source": "Single review",
            "text": "A test review",
            "sentimen": "positif",
            "confidence": 0.9,
            "mixed_note": "-",
            "probabilities": {
                "negatif": 0.02,
                "netral": 0.08,
                "positif": 0.9,
            },
        }

        self.store.save_analyses([record])

        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(
            json.loads(request.data),
            [
                {
                    "source": "Single review",
                    "text": "A test review",
                    "sentimen": "positif",
                    "confidence": 0.9,
                    "mixed_note": "-",
                    "prob_negatif": 0.02,
                    "prob_netral": 0.08,
                    "prob_positif": 0.9,
                }
            ],
        )

    @patch("persistence.urlopen")
    def test_fetch_recent_analyses_maps_database_rows(self, urlopen_mock):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            [
                {
                    "created_at": "2026-11-28T15:00:00+00:00",
                    "source": "Batch CSV",
                    "text": "A test review",
                    "sentimen": "netral",
                    "confidence": 0.7,
                    "mixed_note": "-",
                    "prob_negatif": 0.1,
                    "prob_netral": 0.7,
                    "prob_positif": 0.2,
                }
            ]
        ).encode("utf-8")
        urlopen_mock.return_value = response

        records = self.store.fetch_recent_analyses()

        self.assertEqual(
            records[0],
            {
                "timestamp": "2026-11-28T15:00:00+00:00",
                "source": "Batch CSV",
                "text": "A test review",
                "sentimen": "netral",
                "confidence": 0.7,
                "mixed_note": "-",
                "probabilities": {
                    "negatif": 0.1,
                    "netral": 0.7,
                    "positif": 0.2,
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
