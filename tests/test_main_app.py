import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import main_app as app


class ApplicationTests(unittest.TestCase):
    def test_model_path_independent_of_working_directory(self):
        self.assertEqual(app.DEFAULT_MODEL, Path(app.__file__).resolve().with_name("best.pt"))
        self.assertTrue(app.DEFAULT_MODEL.is_file())

    def test_invalid_arguments(self):
        for options in (["--confidence", "nan"], ["--confidence", "0"],
                        ["--confidence", "1.1"], ["--imgsz", "0"],
                        ["--max-read-failures", "-1"], ["--output", "out.jpg"],
                        ["--image", "a.jpg", "--source", "0"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    app.parse_args(options)
                self.assertEqual(caught.exception.code, 2)

    def test_both_flips_and_default_orientation(self):
        cv2 = MagicMock()
        frame = object()
        self.assertIs(app.transform_frame(cv2, frame, app.parse_args([])), frame)
        app.transform_frame(cv2, frame, app.parse_args(["--flip-vertical", "--flip-horizontal"]))
        cv2.flip.assert_called_once_with(frame, -1)

    def test_failed_capture_is_released(self):
        cv2 = MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.isOpened.return_value = False
        with self.assertRaises(RuntimeError):
            app.open_capture(cv2, 0, "auto")
        capture.release.assert_called_once()

    @patch("main_app.time.sleep")
    def test_disconnected_camera_stops_and_releases(self, sleep):
        cv2 = MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.read.return_value = (False, None)
        args = app.parse_args(["--headless", "--max-read-failures", "3"])
        with self.assertRaisesRegex(RuntimeError, "stopped delivering"):
            app.run(args, cv2, MagicMock())
        self.assertEqual(capture.read.call_count, 3)
        capture.release.assert_called_once()
        cv2.destroyAllWindows.assert_not_called()

    def test_inference_failure_releases_camera_and_windows(self):
        cv2, model = MagicMock(), MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.read.return_value = (True, object())
        model.predict.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            app.run(app.parse_args([]), cv2, model)
        capture.release.assert_called_once()
        cv2.destroyAllWindows.assert_called_once()

    def test_video_eof_terminates(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            video.touch()
            cv2 = MagicMock()
            capture = cv2.VideoCapture.return_value
            capture.read.side_effect = [(True, MagicMock()), (False, None)]
            self.assertEqual(app.run(app.parse_args(["--source", str(video), "--headless"]),
                                     cv2, MagicMock()), 0)
            self.assertEqual(capture.read.call_count, 2)
            capture.release.assert_called_once()

    def test_empty_video_returns_error(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "empty.avi"
            video.touch()
            cv2 = MagicMock()
            cv2.VideoCapture.return_value.read.return_value = (False, None)
            with self.assertRaisesRegex(RuntimeError, "no readable frames"):
                app.run(app.parse_args(["--source", str(video), "--headless"]), cv2, MagicMock())

    def test_image_save_failure_is_reported(self):
        cv2 = MagicMock()
        cv2.imwrite.return_value = False
        with tempfile.TemporaryDirectory() as directory:
            args = app.parse_args(["--image", "test.jpg", "--headless", "--output",
                                   str(Path(directory) / "out.jpg")])
            with self.assertRaisesRegex(RuntimeError, "Cannot save"):
                app.run(args, cv2, MagicMock())

    def test_reset_reopens_camera(self):
        cv2 = MagicMock()
        first, second = MagicMock(), MagicMock()
        cv2.VideoCapture.side_effect = [first, second]
        first.read.return_value = second.read.return_value = (True, MagicMock())
        cv2.waitKey.side_effect = [ord("r"), ord("q")]
        cv2.getWindowProperty.return_value = 1
        self.assertEqual(app.run(app.parse_args([]), cv2, MagicMock()), 0)
        self.assertEqual(cv2.VideoCapture.call_count, 2)
        first.release.assert_called_once()
        second.release.assert_called_once()

    def test_frame_limit_stops_headless_run(self):
        cv2 = MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.read.return_value = (True, MagicMock())
        app.run(app.parse_args(["--headless", "--max-frames", "2"]), cv2, MagicMock())
        self.assertEqual(capture.read.call_count, 2)
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
