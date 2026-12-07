import tempfile
import unittest
from pathlib import Path

import pandas as pd

import app


class DashboardDatasetTests(unittest.TestCase):
    def test_repository_sources_match_retrained_model_dataset(self):
        reviews = app.load_labeled_reviews(
            str(app.OLD_DATA_PATH),
            str(app.NEW_LABELS_PATH),
        )

        self.assertEqual(len(reviews), 5465)
        self.assertEqual(
            reviews["sentimen"].value_counts().to_dict(),
            {"negatif": 2329, "netral": 2280, "positif": 856},
        )

    def test_combines_sources_prefers_new_labels_and_deduplicates_cleaned_text(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            old_path = Path(temporary_directory) / "old.csv"
            new_path = Path(temporary_directory) / "new.csv"
            pd.DataFrame(
                [
                    {
                        "full_text": "Teks lama positif",
                        "sentimen": "positif",
                        "created_at": "2026-11-18T14:38:59Z",
                    },
                    {
                        "full_text": "Teks konflik lama",
                        "sentimen": "positif",
                        "created_at": "2026-11-18T14:38:59Z",
                    },
                    {
                        "full_text": "Info https://lama.example/post",
                        "sentimen": "netral",
                        "created_at": "2026-11-18T14:38:59Z",
                    },
                ]
            ).to_csv(old_path, sep=";", index=False, encoding="cp1252")
            pd.DataFrame(
                [
                    {
                        "full_text": "teks KONFLIK lama",
                        "sentimen": "negatif",
                        "tanggal": "Fri Jul 31 10:10:00 +0000 2026",
                    },
                    {
                        "full_text": "Info https://baru.example/post",
                        "sentimen": "positif",
                        "tanggal": "Fri Jul 31 10:10:00 +0000 2026",
                    },
                    {
                        "full_text": "Teks baru netral",
                        "sentimen": "netral",
                        "tanggal": "Fri Jul 31 10:10:00 +0000 2026",
                    },
                ]
            ).to_csv(new_path, index=False, encoding="utf-8")

            reviews = app.load_labeled_reviews(str(old_path), str(new_path))

        self.assertEqual(len(reviews), 4)
        conflict = reviews.loc[reviews["full_text"].str.lower().eq("teks konflik lama")]
        self.assertEqual(conflict["sentimen"].tolist(), ["negatif"])
        duplicate = reviews.loc[reviews["full_text"].str.startswith("Info ")]
        self.assertEqual(duplicate["sentimen"].tolist(), ["netral"])
        self.assertEqual(reviews["sentimen"].value_counts().to_dict(), {
            "netral": 2,
            "negatif": 1,
            "positif": 1,
        })
        self.assertTrue(reviews["_created_at"].notna().all())


if __name__ == "__main__":
    unittest.main()
