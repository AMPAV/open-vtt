import base64
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock
import wave


MODULE_PATH = Path(__file__).parents[1] / "open-vtt.py"
SPEC = importlib.util.spec_from_file_location("open_vtt", MODULE_PATH)
open_vtt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(open_vtt)


class FakeModels:
    def __init__(self):
        self.request = None

    def generate_content(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(
            text="preface\nWEBVTT\n\n00:00:00.000 --> 00:00:01.000\nTest\n```",
            usage_metadata=None,
        )


class FakeFiles:
    def __init__(self):
        self.uploaded = None

    def upload(self, *, file):
        self.uploaded = file
        return SimpleNamespace(
            name="files/test",
            uri="https://generativelanguage.googleapis.com/files/test",
            mime_type="audio/mp4",
            state=SimpleNamespace(name="ACTIVE"),
        )


class FakeClient:
    def __init__(self):
        self.models = FakeModels()
        self.files = FakeFiles()
        self.closed = False

    def close(self):
        self.closed = True


class FakeBlob:
    def __init__(self, storage, bucket, name):
        self.storage = storage
        self.bucket = bucket
        self.name = name

    def upload_from_filename(self, filename, *, content_type):
        self.storage.uploads.append((filename, self.bucket, self.name, content_type))

    def delete(self):
        self.storage.deleted.append((self.bucket, self.name))


class FakeBucket:
    def __init__(self, storage, name):
        self.storage = storage
        self.name = name

    def blob(self, name):
        return FakeBlob(self.storage, self.name, name)


class FakeStorage:
    def __init__(self):
        self.uploads = []
        self.deleted = []

    def bucket(self, name):
        return FakeBucket(self, name)


class OpenVttAuthTests(unittest.TestCase):
    def test_auto_backend_prefers_api_key_and_falls_back_to_vertex(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(open_vtt.resolve_gemini_backend("test-key"), "developer")
            self.assertEqual(open_vtt.resolve_gemini_backend(None), "vertex")

    def test_create_clients_use_backend_specific_auth(self):
        with mock.patch.object(open_vtt.genai, "Client") as client_class:
            open_vtt.create_gemini_client("developer", "test-key")
        client_class.assert_called_once_with(api_key="test-key")

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_CLOUD_PROJECT": "test-project",
                "GOOGLE_CLOUD_LOCATION": "test-location",
            },
        ), mock.patch.object(open_vtt.genai, "Client") as client_class:
            open_vtt.create_gemini_client("vertex")
        client_class.assert_called_once_with(
            vertexai=True,
            project="test-project",
            location="test-location",
        )

    def _paths(self, root):
        prompt = root / "prompt.md"
        subtitles = root / "subtitles.vtt"
        media = root / "sample.m4a"
        prompt.write_text("Analyze at {{THINKING_LEVEL}} effort.", encoding="utf-8")
        subtitles.write_text("WEBVTT\n", encoding="utf-8")
        media.write_bytes(b"media-bytes")
        return prompt, subtitles, media

    def test_developer_backend_uses_files_api(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            prompt, subtitles, media = self._paths(Path(directory))
            result = open_vtt.call_gemini(
                prompt,
                subtitles,
                media,
                client=client,
                backend="developer",
                api_key="test-key",
            )

        self.assertEqual(result["vtt"], "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nTest")
        self.assertEqual(client.files.uploaded, media)
        self.assertEqual(client.models.request["model"], "gemini-3.1-pro-preview")
        media_part, prompt_text = client.models.request["contents"]
        self.assertEqual(media_part.file_data.mime_type, "audio/mp4")
        self.assertIn("Analyze at HIGH effort.", prompt_text)

    def test_vertex_backend_stages_to_gcs_and_cleans_up(self):
        client = FakeClient()
        storage = FakeStorage()
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            os.environ,
            {"OPEN_VTT_GCS_BUCKET": "gs://test-bucket"},
        ):
            prompt, subtitles, media = self._paths(Path(directory))
            result = open_vtt.call_gemini(
                prompt,
                subtitles,
                media,
                client=client,
                storage_client=storage,
                backend="vertex",
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(storage.uploads), 1)
        self.assertEqual(len(storage.deleted), 1)
        self.assertEqual(storage.uploads[0][1], "test-bucket")
        self.assertEqual(storage.deleted[0], storage.uploads[0][1:3])
        media_part = client.models.request["contents"][0]
        self.assertTrue(media_part.file_data.file_uri.startswith("gs://test-bucket/"))

    def test_vertex_backend_uses_inline_media_without_bucket(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            os.environ,
            {"OPEN_VTT_GCS_BUCKET": ""},
            clear=False,
        ), mock.patch.dict(open_vtt.CONFIG["gemini"], {"gcs_bucket": None}):
            prompt, subtitles, media = self._paths(Path(directory))
            result = open_vtt.call_gemini(
                prompt,
                subtitles,
                media,
                client=client,
                backend="vertex",
            )

        self.assertIsNotNone(result)
        media_part = client.models.request["contents"][0]
        self.assertEqual(media_part.inline_data.data, b"media-bytes")


class OpenVttMediaTests(unittest.TestCase):
    @unittest.skipUnless(open_vtt.HAS_PYAV, "PyAV is not installed")
    def test_pyav_probes_and_decodes_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            media = Path(directory) / "sample.wav"
            with wave.open(str(media), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\x00\x00" * 1600)

            metadata = open_vtt.pyav_check(media)
            audio = open_vtt.load_audio_with_pyav(media)

        self.assertTrue(metadata["has_audio"])
        self.assertFalse(metadata["has_subtitles"])
        self.assertAlmostEqual(metadata["duration"], 0.1, places=2)
        self.assertEqual(len(audio), 1600)

    def test_ffprobe_failure_is_not_masked_by_pyav(self):
        with mock.patch.object(
            open_vtt, "run_command", return_value=(1, "", "invalid media")
        ), mock.patch.object(open_vtt, "pyav_check") as pyav_check:
            result = open_vtt.ffprobe_check(Path("bad.mp4"))

        self.assertEqual(result, {})
        pyav_check.assert_not_called()

    def test_ffprobe_missing_uses_pyav_fallback(self):
        expected = {"has_audio": True}
        with mock.patch.object(
            open_vtt, "run_command", return_value=(-1, "", "not found")
        ), mock.patch.object(open_vtt, "pyav_check", return_value=expected) as pyav_check:
            result = open_vtt.ffprobe_check(Path("sample.mp4"))

        self.assertEqual(result, expected)
        pyav_check.assert_called_once_with(Path("sample.mp4"))


class OpenVttServerTests(unittest.TestCase):
    def test_server_allows_immediate_address_reuse(self):
        self.assertTrue(open_vtt.OpenVTTTCPServer.allow_reuse_address)

    def test_player_routes_allow_only_static_assets_and_configured_media(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_dir = root / "app"
            media_dir = root / "media"
            base_dir.mkdir()
            media_dir.mkdir()
            player = base_dir / "player.html"
            script = base_dir / "player.js"
            source = base_dir / "open-vtt.py"
            configured_media = media_dir / "Test Video.mp4"
            unconfigured_media = media_dir / "private.mp4"
            for path in (player, script, source, configured_media, unconfigured_media):
                path.write_text("test", encoding="utf-8")

            kwargs = {
                "base_dir": base_dir,
                "media_dir": media_dir,
                "allowed_media": {"Test Video.mp4"},
            }
            self.assertEqual(open_vtt.resolve_player_path("/", **kwargs), player)
            self.assertEqual(
                open_vtt.resolve_player_path("/player.js?v=1", **kwargs), script
            )
            self.assertEqual(
                open_vtt.resolve_player_path("/media/Test%20Video.mp4", **kwargs),
                configured_media,
            )
            self.assertEqual(
                open_vtt.resolve_player_path("/Test%20Video.mp4", **kwargs),
                configured_media,
            )
            self.assertIsNone(
                open_vtt.resolve_player_path("/open-vtt.py", **kwargs)
            )
            self.assertIsNone(
                open_vtt.resolve_player_path("/media/private.mp4", **kwargs)
            )
            self.assertIsNone(open_vtt.resolve_player_path("/media/", **kwargs))

    def test_player_routes_reject_path_traversal_and_escaping_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_dir = root / "app"
            media_dir = root / "media"
            base_dir.mkdir()
            media_dir.mkdir()
            secret = root / "secret.txt"
            secret.write_text("secret", encoding="utf-8")

            kwargs = {
                "base_dir": base_dir,
                "media_dir": media_dir,
                "allowed_media": {
                    "../secret.txt",
                    "secret-link.txt",
                    "invalid\x00name",
                },
            }
            self.assertIsNone(
                open_vtt.resolve_player_path("/media/../secret.txt", **kwargs)
            )
            self.assertIsNone(
                open_vtt.resolve_player_path(
                    "/media/%2e%2e%2fsecret.txt", **kwargs
                )
            )
            self.assertIsNone(
                open_vtt.resolve_player_path(
                    "/media/invalid%00name", **kwargs
                )
            )

            link = media_dir / "secret-link.txt"
            try:
                link.symlink_to(secret)
            except OSError as error:
                self.skipTest(f"Symlinks unavailable: {error}")
            self.assertIsNone(
                open_vtt.resolve_player_path("/media/secret-link.txt", **kwargs)
            )

    def test_player_config_excludes_backend_configuration(self):
        cloud_bucket = {
            "local": False,
            "video": ["sample.mp4"],
            "vtt": ["sample.vtt"],
        }
        with mock.patch.dict(
            open_vtt.CONFIG,
            {"cloud-bucket": cloud_bucket, "gemini": {"project": "private"}},
            clear=True,
        ):
            player_config = open_vtt.get_player_config()

        self.assertEqual(player_config, {"cloud-bucket": cloud_bucket})
        self.assertNotIn("gemini", player_config)

    def test_local_player_discovers_and_serves_only_files_in_selected_folder(self):
        bucket = {"local": True, "localPath": "media/test", "video": ["old.mp4"]}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            open_vtt.CONFIG, {"cloud-bucket": bucket}
        ), mock.patch.object(open_vtt, "MEDIA_DIR", Path(tmp)):
            media_root = Path(tmp)
            test_dir = media_root / "test"
            test_dir.mkdir()
            (test_dir / "nested.mp4").mkdir()
            (media_root / "outside.mp4").touch()
            for name in ("Z Clip.MP4", "a.webm", "captions.vtt", "debug.log", ".hidden.mp4"):
                (test_dir / name).touch()

            listed = open_vtt.get_player_config()["cloud-bucket"]
            self.assertEqual(listed["localPath"], "/media/test")
            self.assertEqual(listed["video"], ["a.webm", "Z Clip.MP4"])
            self.assertEqual(listed["vtt"], ["captions.vtt"])
            self.assertEqual(bucket["video"], ["old.mp4"])
            self.assertEqual(
                open_vtt.resolve_player_path("/media/test/Z%20Clip.MP4"),
                test_dir / "Z Clip.MP4",
            )
            for url in ("/media/outside.mp4", "/media/test/debug.log",
                        "/media/test/nested.mp4", "/media/test/.hidden.mp4"):
                with self.subTest(url=url):
                    self.assertIsNone(open_vtt.resolve_player_path(url))

            (test_dir / "captions.vtt").unlink()
            (test_dir / "new.vtt").touch()
            self.assertEqual(
                open_vtt.get_player_config()["cloud-bucket"]["vtt"], ["new.vtt"]
            )
            self.assertIsNone(open_vtt.resolve_player_path("/media/test/captions.vtt"))
            self.assertEqual(
                open_vtt.resolve_player_path("/media/test/new.vtt"), test_dir / "new.vtt"
            )

    def test_local_player_accepts_default_parent_relative_media_path(self):
        bucket = {"local": True, "localPath": "../media", "video": [], "vtt": []}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            open_vtt.CONFIG, {"cloud-bucket": bucket}
        ), mock.patch.object(open_vtt, "MEDIA_DIR", Path(tmp)):
            video = Path(tmp) / "sample.mp4"
            video.touch()

            for local_path in ("../media", "media/", "/media"):
                with self.subTest(local_path=local_path):
                    bucket["localPath"] = local_path
                    listed = open_vtt.get_player_config()["cloud-bucket"]
                    self.assertEqual(listed["localPath"], "/media")
                    self.assertEqual(listed["video"], ["sample.mp4"])
                    self.assertEqual(listed["vtt"], [])
                    self.assertEqual(open_vtt.resolve_player_path("/media/sample.mp4"), video)

    def test_local_player_lists_and_serves_recognized_audio_and_video(self):
        bucket = {"local": True, "localPath": "media/"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            open_vtt.CONFIG, {"cloud-bucket": bucket}
        ), mock.patch.object(open_vtt, "MEDIA_DIR", Path(tmp)):
            media_dir = Path(tmp)
            playable = ["AMP Intro.M4A", "clip.mp3", "clip.mp4", "clip.wav"]
            for name in playable + ["archive.wav.gz", "image.jpg", "notes.txt"]:
                (media_dir / name).touch()

            self.assertEqual(open_vtt.get_player_config()["cloud-bucket"]["video"], playable)
            self.assertEqual(
                open_vtt.resolve_player_path("/media/AMP%20Intro.M4A"),
                media_dir / "AMP Intro.M4A",
            )
            self.assertIsNone(open_vtt.resolve_player_path("/media/archive.wav.gz"))

    def test_local_player_excludes_symlinks_and_missing_folders(self):
        bucket = {"local": True, "localPath": "../media/test"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            open_vtt.CONFIG, {"cloud-bucket": bucket}
        ):
            root = Path(tmp)
            media_root = root / "media"
            test_dir = media_root / "test"
            test_dir.mkdir(parents=True)
            outside = root / "outside"
            outside.mkdir()
            (outside / "sample.mp4").touch()
            try:
                (test_dir / "linked.mp4").symlink_to(outside / "sample.mp4")
                (media_root / "linked").symlink_to(outside, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Symlinks unavailable: {error}")

            with mock.patch.object(open_vtt, "MEDIA_DIR", media_root):
                self.assertIsNone(open_vtt.resolve_player_path("/media/test/linked.mp4"))
                self.assertEqual(open_vtt.get_player_config()["cloud-bucket"]["video"], [])
                for folder in ("linked", "missing"):
                    with self.subTest(folder=folder):
                        bucket["localPath"] = f"media/{folder}"
                        self.assertEqual(open_vtt.get_player_config()["cloud-bucket"]["video"], [])
                        self.assertIsNone(
                            open_vtt.resolve_player_path(f"/media/{folder}/sample.mp4")
                        )

    def test_basic_auth_header_validation(self):
        credentials = ("openvtt-test", "test-password")
        valid_token = base64.b64encode(
            b"openvtt-test:test-password"
        ).decode("ascii")
        wrong_token = base64.b64encode(
            b"openvtt-test:wrong-password"
        ).decode("ascii")

        self.assertTrue(
            open_vtt.validate_basic_auth_header(
                f"Basic {valid_token}", credentials
            )
        )
        self.assertTrue(open_vtt.validate_basic_auth_header(None, None))
        for header in (
            None,
            "Bearer token",
            "Basic not-base64!",
            f"Basic {wrong_token}",
            "Basic " + base64.b64encode(b"missing-colon").decode("ascii"),
        ):
            with self.subTest(header=header):
                self.assertFalse(
                    open_vtt.validate_basic_auth_header(header, credentials)
                )

    def test_handler_challenges_missing_credentials(self):
        handler = object.__new__(open_vtt.OpenVTTHandler)
        handler.headers = {}
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()
        with mock.patch.dict(
            os.environ,
            {
                open_vtt.BASIC_AUTH_USERNAME_ENV: "openvtt-test",
                open_vtt.BASIC_AUTH_PASSWORD_ENV: "test-password",
            },
            clear=True,
        ):
            authorized = handler._authorize_request()

        self.assertFalse(authorized)
        handler.send_response.assert_called_once_with(401)
        handler.send_header.assert_any_call(
            "WWW-Authenticate", 'Basic realm="Open-VTT", charset="UTF-8"'
        )
        handler.end_headers.assert_called_once_with()

    def test_server_access_requires_complete_auth_for_non_loopback(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(open_vtt.validate_server_access("127.0.0.1"))
            with self.assertRaisesRegex(ValueError, "credentials are required"):
                open_vtt.validate_server_access("0.0.0.0")

        with mock.patch.dict(
            os.environ,
            {open_vtt.BASIC_AUTH_USERNAME_ENV: "openvtt-test"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "must both be non-empty"):
                open_vtt.validate_server_access("127.0.0.1")

        with mock.patch.dict(
            os.environ,
            {
                open_vtt.BASIC_AUTH_USERNAME_ENV: "openvtt-test",
                open_vtt.BASIC_AUTH_PASSWORD_ENV: "test-password",
            },
            clear=True,
        ):
            self.assertEqual(
                open_vtt.validate_server_access("0.0.0.0"),
                ("openvtt-test", "test-password"),
            )

    def test_server_binds_to_loopback_by_default(self):
        server_context = mock.MagicMock()
        server_context.__enter__.return_value.serve_forever.side_effect = (
            KeyboardInterrupt
        )
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            open_vtt, "OpenVTTTCPServer", return_value=server_context
        ) as server_class:
            open_vtt.cmd_serve(port=8105)

        server_class.assert_called_once_with(
            ("127.0.0.1", 8105), open_vtt.OpenVTTHandler
        )

    def test_server_accepts_explicit_host(self):
        server_context = mock.MagicMock()
        server_context.__enter__.return_value.serve_forever.side_effect = (
            KeyboardInterrupt
        )
        with mock.patch.dict(
            os.environ,
            {
                open_vtt.BASIC_AUTH_USERNAME_ENV: "openvtt-test",
                open_vtt.BASIC_AUTH_PASSWORD_ENV: "test-password",
            },
            clear=True,
        ), mock.patch.object(
            open_vtt, "OpenVTTTCPServer", return_value=server_context
        ) as server_class:
            open_vtt.cmd_serve(port=8105, host="192.0.2.10")

        server_class.assert_called_once_with(
            ("192.0.2.10", 8105), open_vtt.OpenVTTHandler
        )


if __name__ == "__main__":
    unittest.main()
