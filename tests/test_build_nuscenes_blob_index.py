import io
import json
import sqlite3
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pcor.archive_utils import init_member_index_db
from scripts.build_nuscenes_blob_index import build_scene_coverage


def _add_json(tf: tarfile.TarFile, name: str, payload) -> None:
    raw = json.dumps(payload).encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


class BuildNuScenesBlobIndexTests(unittest.TestCase):
    def test_build_scene_coverage_uses_sample_data_channel_mapping(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_archive = root / "meta.tgz"
            index_db = root / "member_index.sqlite"

            with tarfile.open(metadata_archive, "w:gz") as tf:
                _add_json(
                    tf,
                    "v1.0-trainval/scene.json",
                    [{"token": "scene_tok", "name": "scene-0001", "first_sample_token": "sample_tok"}],
                )
                _add_json(
                    tf,
                    "v1.0-trainval/sample.json",
                    [{"token": "sample_tok", "next": "", "prev": "", "scene_token": "scene_tok"}],
                )
                _add_json(
                    tf,
                    "v1.0-trainval/sample_data.json",
                    [
                        {
                            "token": "cam_sd",
                            "sample_token": "sample_tok",
                            "calibrated_sensor_token": "cal_cam",
                            "filename": "samples/CAM_FRONT/frame.jpg",
                            "is_key_frame": True,
                        },
                        {
                            "token": "lidar_sd",
                            "sample_token": "sample_tok",
                            "calibrated_sensor_token": "cal_lidar",
                            "filename": "samples/LIDAR_TOP/frame.pcd.bin",
                            "is_key_frame": True,
                        },
                    ],
                )
                _add_json(
                    tf,
                    "v1.0-trainval/calibrated_sensor.json",
                    [
                        {"token": "cal_cam", "sensor_token": "sensor_cam"},
                        {"token": "cal_lidar", "sensor_token": "sensor_lidar"},
                    ],
                )
                _add_json(
                    tf,
                    "v1.0-trainval/sensor.json",
                    [
                        {"token": "sensor_cam", "channel": "CAM_FRONT"},
                        {"token": "sensor_lidar", "channel": "LIDAR_TOP"},
                    ],
                )
                for table in ("category", "attribute", "visibility", "instance", "ego_pose", "log", "sample_annotation", "map"):
                    _add_json(tf, f"v1.0-trainval/{table}.json", [])

            conn = init_member_index_db(index_db)
            conn.executemany(
                "INSERT INTO members(member_path, archive_path, member_size) VALUES (?, ?, ?)",
                [
                    ("samples/CAM_FRONT/frame.jpg", str((root / "blob.tgz").resolve()), 10),
                    ("samples/LIDAR_TOP/frame.pcd.bin", str((root / "blob.tgz").resolve()), 10),
                ],
            )
            conn.commit()
            conn.close()

            with mock.patch(
                "scripts.build_nuscenes_blob_index.load_split_mapping",
                return_value={"scene-0001": "train"},
            ):
                coverage = build_scene_coverage(
                    metadata_archive=metadata_archive,
                    index_db=index_db,
                    version="v1.0-trainval",
                    camera="CAM_FRONT",
                    lidar_channel="LIDAR_TOP",
                    limit_scenes=-1,
                )

            self.assertEqual(len(coverage["scene_coverage"]), 1)
            row = coverage["scene_coverage"][0]
            self.assertEqual(row["scene_name"], "scene-0001")
            self.assertEqual(row["status"], "full")
            self.assertEqual(row["frames_total"], 1)
            self.assertEqual(row["frames_full"], 1)


if __name__ == "__main__":
    unittest.main()
