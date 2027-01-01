"""xeway's picture reader: the modes a config may use, and a reader attached on the first turn-on when the config has
no vision section but its family supports one.  Without a GPU or the Hub.
Run: python3 -m unittest discover -s tests"""
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_vision", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_vision", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

SWIFT = {"family": "swift", "arch": "qwen", "vision": True,
         "mmproj": {"repo": "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                    "path": "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf"}}
PLAIN = {"family": "unsloth", "arch": "qwen", "vision": False}     # no encoder in this variation
NEMO = {"family": "nemochonk-unsloth", "arch": "nemochonk", "vision": False}
SENSE = {"family": "sensenova-loop-qsa", "arch": "sensenova", "vision": True,
         "mmproj": {"repo": "sensenova/SenseNova-Loop-9B-GGUF", "path": "mmproj-SenseNova-Loop-9B-F16.gguf"}}


class AttachOnTurnOn(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.models = self.dir / "models" / "swift"
        self.models.mkdir(parents=True)
        self.native = self.models / "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        self.native.write_bytes(b"weights")
        self.mmproj = self.models / "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf"
        self.mmproj.write_bytes(b"encoder")
        self.engine = self.dir / "release" / "engine"
        self.engine.mkdir(parents=True)
        self.reader = self.engine / "xestrata-vision"
        self.reader.write_bytes(b"reader")
        self.cfg_path = self.dir / "configs" / "xeway-swift.json"
        self.cfg_path.parent.mkdir()
        self.cfg = {"exe": str(self.engine / "strata"),
                    "args": ["--native", str(self.native), "--max-context", "131072"],
                    "xeway": {"family": "swift"}}
        self.cfg_path.write_text(json.dumps(self.cfg))
        self.m = {"id": "xeway-swift", "path": self.cfg_path, "cfg": self.cfg}

    def modes(self, fam):
        with mock.patch.object(X, "family_of", lambda m: fam):
            return X.vision_modes(json.loads(self.cfg_path.read_text()))

    def save(self, mode, fam=SWIFT, video=None):
        with mock.patch.object(X, "family_of", lambda m: fam):
            X.save_vision(self.m, mode, video)
        return json.loads(self.cfg_path.read_text())

    def test_modes_offered_when_a_reader_could_be_attached(self):
        self.assertEqual(self.modes(SWIFT), (list(X.VISION_MODES), ""))

    def test_modes_stay_off_when_the_family_reads_no_pictures(self):
        self.assertEqual(self.modes(PLAIN)[0], ["off"])
        modes, why = self.modes(NEMO)
        self.assertEqual(modes, ["off"])
        self.assertIn("NemoChonk", why)

    def test_modes_stay_off_when_the_encoder_is_not_here(self):
        self.mmproj.unlink()
        self.assertEqual(self.modes(SWIFT)[0], ["off"])

    def test_modes_stay_off_when_no_reader_is_known(self):
        self.reader.unlink()
        with mock.patch.object(X, "vision_exe", lambda: None):
            self.assertEqual(self.modes(SWIFT)[0], ["off"])

    def test_first_turn_on_attaches_the_reader(self):
        cfg = self.save("images")
        v = cfg["vision"]
        self.assertEqual(v["exe"], str(self.reader))       # the release's own reader beside the engine
        self.assertEqual(v["mmproj"], str(self.mmproj))     # the family's encoder beside the model
        self.assertEqual(v["model"], str(self.native))
        self.assertEqual((v["gpu"], v["max_tokens"]), (False, 1024))
        self.assertIn("--vision", cfg["args"])
        self.assertNotIn("video", v)                        # images only: no video block yet
        self.assertEqual(X.vision_mode(cfg), "images")
        self.assertEqual(X.vision_modes(cfg)[0], list(X.VISION_MODES))

    def test_first_turn_on_attaches_the_reader_from_an_installed_config(self):
        self.reader.unlink()                                # no reader beside the engine: one an installed config names
        other = self.dir / "elsewhere" / "xestrata-vision"
        other.parent.mkdir()
        other.write_bytes(b"reader")
        with mock.patch.object(X, "vision_exe", lambda: other):
            cfg = self.save("images")
        self.assertEqual(cfg["vision"]["exe"], str(other))

    def test_turning_video_on_attaches_and_adds_the_video_block(self):
        cfg = self.save("video")
        self.assertEqual(cfg["vision"]["video"],
                         {"enabled": True, "fps": 1.0, "max_frames": 16, "frame_tokens": 256})
        self.assertEqual(X.vision_mode(cfg), "video")

    def test_video_refused_where_the_family_offers_images_only(self):
        (self.models / "mmproj-SenseNova-Loop-9B-F16.gguf").write_bytes(b"encoder")
        with self.assertRaises(ValueError):
            self.save("video", fam=SENSE)
        cfg = self.save("images", fam=SENSE)
        self.assertEqual(X.vision_mode(cfg), "images")

    def test_turn_on_refused_where_the_family_reads_no_pictures(self):
        with self.assertRaises(ValueError):
            self.save("images", fam=PLAIN)
        self.assertNotIn("vision", json.loads(self.cfg_path.read_text()))

    def test_off_attaches_nothing(self):
        cfg = self.save("off")
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_a_stashed_reader_is_restored_not_replaced(self):
        stashed = {"exe": "/old/reader", "mmproj": str(self.mmproj), "model": str(self.native),
                   "gpu": False, "max_tokens": 512}
        self.cfg["xeway"]["vision_off"] = stashed
        self.cfg_path.write_text(json.dumps(self.cfg))
        cfg = self.save("images")
        self.assertEqual(cfg["vision"], stashed)            # the same reader comes back
        self.assertNotIn("vision_off", cfg["xeway"])
        self.assertEqual(cfg["vision"]["max_tokens"], 512)

    def test_turn_off_then_on_keeps_the_attached_reader(self):
        self.save("video")
        cfg = self.save("off")
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])
        self.assertIn("vision_off", cfg["xeway"])
        cfg = self.save("images")
        self.assertEqual(X.vision_mode(cfg), "images")
        self.assertEqual(cfg["vision"]["video"]["enabled"], False)   # the block stays, video off

    def test_glimmer_offers_video_and_accepts_600_frames(self):
        glimmer = X.variant("glimmer-unsloth")
        mm = self.models / Path(glimmer["mmproj"]["path"]).name
        mm.write_bytes(b"encoder")
        self.assertEqual(self.modes(glimmer), (list(X.VISION_MODES), ""))
        cfg = self.save("video", fam=glimmer, video={"fps": 2.0, "max_frames": 600, "frame_tokens": 256})
        self.assertEqual(cfg["vision"]["video"]["max_frames"], 600)
        self.assertEqual(X.vision_mode(cfg), "video")

    def test_native_pack_attachable_vision_respects_family_vision_cfg_and_video(self):
        pack = self.dir / "packs" / "nc-pack"
        pack.mkdir(parents=True)
        (pack / "vision.bin").write_bytes(b"vbin")
        (pack / "vision.txt").write_text("vtxt")
        (pack / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-nemochonk-v1",
            "vision": {"status": "ready", "file": "vision.bin", "index": "vision.txt"},
        }))
        cfg = {"exe": str(self.engine / "strata"), "args": ["--native", str(pack)],
               "xeway": {"family": "nemochonk-autoround-native"}}
        sec = X.attachable_vision(cfg, X.variant("nemochonk-autoround-native"))
        self.assertIsNotNone(sec)
        self.assertEqual(sec["max_tokens"], 2116)
        self.assertEqual(sec["mmproj"], str(pack / "vision.bin"))
        self.assertNotIn("video", sec)


if __name__ == "__main__":
    unittest.main()
