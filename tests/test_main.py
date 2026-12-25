import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import rfm_table  # noqa: E402


def sample_transactions():
    rows = []
    # Customer 1: frequent, recent, high spend. Customer 2: one old order.
    for i in range(10):
        rows.append({"CustomerID": 1, "InvoiceNo": f"A{i}",
                     "InvoiceDate": pd.Timestamp("2011-11-01") + pd.Timedelta(days=i),
                     "Quantity": 5, "Revenue": 100.0, "Country": "United Kingdom"})
    rows.append({"CustomerID": 2, "InvoiceNo": "B0",
                 "InvoiceDate": pd.Timestamp("2011-01-01"),
                 "Quantity": 1, "Revenue": 10.0, "Country": "France"})
    # Fillers so quintile scoring has enough distinct customers.
    for cid in range(3, 13):
        rows.append({"CustomerID": cid, "InvoiceNo": f"C{cid}",
                     "InvoiceDate": pd.Timestamp("2011-06-01"),
                     "Quantity": 1, "Revenue": 20.0, "Country": "Germany"})
    return pd.DataFrame(rows)


class TestRfmTable(unittest.TestCase):
    def test_frequency_and_monetary(self):
        rfm = rfm_table(sample_transactions(), pd.Timestamp("2011-12-01"))
        top = rfm.set_index("CustomerID").loc[1]
        self.assertEqual(top.frequency, 10)
        self.assertEqual(top.monetary, 1000.0)

    def test_scores_in_range_and_segment_assigned(self):
        rfm = rfm_table(sample_transactions(), pd.Timestamp("2011-12-01"))
        for col in ["R_score", "F_score", "M_score"]:
            self.assertTrue(rfm[col].between(1, 5).all())
        self.assertTrue(rfm.segment.notna().all())


if __name__ == "__main__":
    unittest.main()
