import unittest

import torch

from pcor.data.pair_dataset import PairSample, collate_pair


class CollatePairTests(unittest.TestCase):
    def test_empty_ground_truth_keeps_six_columns(self):
        sample = PairSample(
            img0=torch.zeros(3, 64, 64),
            gt0=torch.zeros((0, 5), dtype=torch.float32),
            ids0=torch.zeros((0,), dtype=torch.long),
            img1=torch.zeros(3, 64, 64),
            gt1=torch.zeros((0, 5), dtype=torch.float32),
            ids1=torch.zeros((0,), dtype=torch.long),
            vis0=torch.zeros((0,), dtype=torch.long),
            vis1=torch.zeros((0,), dtype=torch.long),
            meta0={"frame": 0},
            meta1={"frame": 1},
            lidar0=torch.zeros((0, 4), dtype=torch.float32),
            lidar1=torch.zeros((0, 4), dtype=torch.float32),
            lidar_uv0=torch.zeros((0, 2), dtype=torch.float32),
            lidar_uv1=torch.zeros((0, 2), dtype=torch.float32),
            key0="frame0",
            key1="frame1",
        )

        batch = collate_pair([sample])

        self.assertEqual(tuple(batch["gt0"].shape), (0, 6))
        self.assertEqual(tuple(batch["gt1"].shape), (0, 6))
        self.assertEqual(tuple(batch["ids0"].shape), (0, 2))
        self.assertEqual(tuple(batch["ids1"].shape), (0, 2))
        self.assertEqual(tuple(batch["vis0"].shape), (0, 2))
        self.assertEqual(tuple(batch["vis1"].shape), (0, 2))
        self.assertEqual(batch["meta0"][0]["frame"], 0)
        self.assertEqual(batch["meta1"][0]["frame"], 1)
        self.assertEqual(tuple(batch["lidar0"][0].shape), (0, 4))
        self.assertEqual(tuple(batch["lidar_uv1"][0].shape), (0, 2))
        self.assertEqual(batch["key0"][0], "frame0")
        self.assertEqual(batch["key1"][0], "frame1")


if __name__ == "__main__":
    unittest.main()
