import unittest
import io
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch

from pcor.archive_utils import format_archive_uri
from pcor.lidar_utils import load_lidar_points
from pcor.lidar_utils import extract_proposal_lidar_stats_from_projected


class LidarUtilsTests(unittest.TestCase):
    def test_extract_stats_does_not_reference_undefined_max_sweeps(self):
        boxes = torch.tensor([[1.0, 1.0, 9.0, 9.0]], dtype=torch.float32)
        points_cam = torch.tensor([[0.0, 0.5, 10.0, 0.8]], dtype=torch.float32)
        uv = torch.tensor([[5.0, 5.0]], dtype=torch.float32)
        frame_meta = {"lidar": {"current": {"filename": "samples/LIDAR_TOP/example.bin"}}}

        out = extract_proposal_lidar_stats_from_projected(
            boxes_xyxy_letterbox=boxes,
            frame_meta=frame_meta,
            points_cam=points_cam,
            uv=uv,
        )

        self.assertEqual(tuple(out.shape), (1, 10))
        self.assertGreaterEqual(float(out[0, 0].item()), 1.0)

    def test_load_lidar_points_from_tar_uri(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "lidar.tgz"
            pts = np.asarray(
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0],
                    [6.0, 7.0, 8.0, 9.0, 10.0],
                ],
                dtype=np.float32,
            )
            raw = pts.tobytes()
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo("samples/LIDAR_TOP/example.pcd.bin")
                info.size = len(raw)
                tf.addfile(info, io.BytesIO(raw))

            loaded = load_lidar_points(format_archive_uri(archive, "samples/LIDAR_TOP/example.pcd.bin"))
            self.assertEqual(tuple(loaded.shape), (2, 4))
            self.assertAlmostEqual(float(loaded[1, 2]), 8.0)


if __name__ == "__main__":
    unittest.main()
