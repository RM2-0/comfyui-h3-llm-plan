import json
import unittest
from unittest import mock

import llm_plan_core as L

PROMPT = (
    "At about 00:10-00:13 the band enters the square.\n"
    "At about 00:14-00:17 the band passes the fountain.\n"
    "At about 00:17-00:20 the band leaves the square.\n"
)


class SegmentPolicyTest(unittest.TestCase):
    def test_uses_14s_overlap_anchor(self):
        with mock.patch.object(L, "chat", return_value=(json.dumps({"index": 1, "reason": "14s overlap"}), "", 0.1)):
            part1, part2, plan = L.segment_prompt(PROMPT)
        self.assertEqual(plan["anchor_seconds"], 14.0)
        self.assertEqual(plan["cut_time"], 14.0)
        self.assertEqual(plan["h3_window"], 17.0)
        self.assertEqual(plan["seam_time"], 16.5)
        self.assertEqual(plan["trim_frames"], 17)
        self.assertEqual(plan["delivered_first_frames"], 396)
        self.assertTrue(part1.startswith("At about 00:10-00:13"))
        self.assertTrue(part2.startswith("At about 00:14-00:17"))
        self.assertEqual(part1 + part2, PROMPT)

    def test_rejects_out_of_window(self):
        with mock.patch.object(L, "chat", return_value=(json.dumps({"index": 2}), "", 0.1)):
            with self.assertRaisesRegex(ValueError, "14.5"):
                L.segment_prompt(PROMPT)


if __name__ == "__main__":
    unittest.main()
