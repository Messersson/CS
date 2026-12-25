import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.catalog import SKIN_TEMPLATES, WEAR_LEVELS, catalog_items
from cs_quant.data import split_item_id


class CatalogTests(unittest.TestCase):
    def test_catalog_expands_all_wear_levels(self):
        items = catalog_items()
        self.assertEqual(len(items), len(SKIN_TEMPLATES) * len(WEAR_LEVELS))
        awp_asiimov = [item for item in items if item["weapon"] == "AWP" and item["finish"] == "Asiimov"]
        self.assertEqual({item["wear"] for item in awp_asiimov}, set(WEAR_LEVELS))

    def test_split_item_id_extracts_wear(self):
        parsed = split_item_id("AK-47 | Redline (Field-Tested)")
        self.assertEqual(parsed["weapon"], "AK-47")
        self.assertEqual(parsed["finish"], "Redline")
        self.assertEqual(parsed["wear"], "Field-Tested")


if __name__ == "__main__":
    unittest.main()
