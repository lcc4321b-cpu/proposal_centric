import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pcor.archive_utils import (
    archive_contains_prefix,
    archive_has_member,
    discover_archives,
    format_archive_uri,
    init_member_index_db,
    locate_member,
    lookup_member_in_index,
    lookup_member_record_in_index,
    parse_archive_uri,
    read_archive_bytes,
    read_archive_json,
)


class ArchiveUtilsTests(unittest.TestCase):
    def test_archive_member_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "dataset.tgz"
            payload = json.dumps({"ok": True}).encode("utf-8")
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo("v1.0-trainval/scene.json")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            self.assertEqual(discover_archives(root), [archive.resolve()])
            self.assertTrue(archive_has_member(archive, "v1.0-trainval/scene.json"))
            self.assertEqual(read_archive_json(archive, "v1.0-trainval/scene.json"), {"ok": True})
            resolved = locate_member(root, "v1.0-trainval/scene.json", archives=[archive])
            self.assertIsNotNone(resolved)
            parsed = parse_archive_uri(resolved)
            self.assertIsNotNone(parsed)
            archive_path, member = parsed
            self.assertEqual(archive_path, archive.resolve())
            self.assertEqual(member, "v1.0-trainval/scene.json")
            self.assertEqual(format_archive_uri(archive, member), resolved)
            self.assertTrue(archive_contains_prefix(archive, "v1.0-trainval"))

    def test_read_archive_bytes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "lidar.tgz"
            arr = np.arange(10, dtype=np.float32).tobytes()
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo("samples/LIDAR_TOP/example.pcd.bin")
                info.size = len(arr)
                tf.addfile(info, io.BytesIO(arr))
            self.assertEqual(read_archive_bytes(archive, "samples/LIDAR_TOP/example.pcd.bin"), arr)

    def test_locate_member_archives_only_skips_local_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            local_dir = root / "samples" / "CAM_FRONT"
            local_dir.mkdir(parents=True, exist_ok=True)
            local_file = local_dir / "frame.jpg"
            local_file.write_bytes(b"local")

            archive = root / "dataset.tgz"
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo("samples/CAM_FRONT/frame.jpg")
                payload = b"archive"
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            resolved = locate_member(
                root,
                "samples/CAM_FRONT/frame.jpg",
                archives=[archive],
                allow_local=False,
            )
            self.assertEqual(
                resolved,
                format_archive_uri(archive, "samples/CAM_FRONT/frame.jpg"),
            )

    def test_discover_archives_supports_extra_roots(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_root = root / "nuscenes_stub"
            dataset_root.mkdir(parents=True, exist_ok=True)
            repo_root = root / "repo"
            repo_root.mkdir(parents=True, exist_ok=True)
            archive = repo_root / "v1.0-trainval09_blobs.tgz"
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo("samples/CAM_FRONT/frame.jpg")
                payload = b"blob"
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            found = discover_archives(dataset_root, extra_roots=[repo_root])
            self.assertEqual(found, [archive.resolve()])

    def test_locate_member_uses_sqlite_member_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "v1.0-trainval09_blobs.tgz"
            archive.write_bytes(b"placeholder")
            index_db = root / "member_index.sqlite"
            conn = init_member_index_db(index_db)
            conn.execute(
                "INSERT INTO members(member_path, archive_path, member_size) VALUES (?, ?, ?)",
                ("samples/CAM_FRONT/frame.jpg", str(archive.resolve()), 123),
            )
            conn.commit()
            conn.close()

            self.assertEqual(
                lookup_member_in_index(index_db, "samples/CAM_FRONT/frame.jpg"),
                archive.resolve(),
            )
            self.assertEqual(
                locate_member(
                    root / "does_not_exist",
                    "samples/CAM_FRONT/frame.jpg",
                    archives=[],
                    allow_local=False,
                    member_index_db=index_db,
                ),
                format_archive_uri(archive, "samples/CAM_FRONT/frame.jpg"),
            )

    def test_read_archive_bytes_uses_sqlite_offsets_when_available(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "lidar.tgz"
            member_name = "samples/LIDAR_TOP/example.pcd.bin"
            arr = np.arange(10, dtype=np.float32).tobytes()
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo(member_name)
                info.size = len(arr)
                tf.addfile(info, io.BytesIO(arr))

            with tarfile.open(archive, "r:gz") as tf:
                member = tf.getmember(member_name)
                member_offset = int(member.offset or 0)
                data_offset = int(member.offset_data or 0)

            index_db = root / "member_index.sqlite"
            conn = init_member_index_db(index_db)
            conn.execute(
                "INSERT INTO members(member_path, archive_path, member_size, member_offset, data_offset) "
                "VALUES (?, ?, ?, ?, ?)",
                (member_name, str(archive.resolve()), len(arr), member_offset, data_offset),
            )
            conn.commit()
            conn.close()

            row = lookup_member_record_in_index(index_db, member_name, archive_path=archive)
            self.assertIsNotNone(row)
            self.assertEqual(int(row["data_offset"]), data_offset)

            with mock.patch("pcor.archive_utils._archive_members_cached", side_effect=AssertionError("fallback scan should not run")):
                self.assertEqual(read_archive_bytes(archive, member_name, member_index_db=index_db), arr)


if __name__ == "__main__":
    unittest.main()
