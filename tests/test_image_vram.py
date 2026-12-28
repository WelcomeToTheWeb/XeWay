"""xeway image-vram: the choice written into every config with image generation, without a GPU (the image engine's
NEED is given, never asked).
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
_loader = importlib.machinery.SourceFileLoader("xeway_cli_vram", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_vram", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

A, B = "0000:03:00.0", "0000:07:00.0"
NEED = {"least_mib": 2714, "full_mib": 12619}


def cfg_with(choice=None, reserve="2048", policy="auto"):
    imgs = {"exe": "/r/engine/xestrata-image", "model_name": "qwen-image-turbo", "gpu_policy": policy}
    if choice:
        imgs["keep_vram"] = choice
    cfg = {"exe": "/r/engine/strata", "gpu_pci": A, "split_pci": [B],
           "args": ["--layer-split", "21", "--vram-reserve-mib", reserve], "images": imgs,
           "image_models": [{"exe": imgs["exe"], "model_name": "qwen-image", "gpu_policy": policy}]}
    return cfg


class TheChoice(unittest.TestCase):
    def test_a_config_without_the_key_reads_as_none(self):
        self.assertEqual(X.image_vram_of(cfg_with()), "none")

    def test_the_section_records_it(self):
        cfg = cfg_with()
        X.set_image_vram(cfg, "streamed", need=NEED)
        self.assertEqual(X.image_vram_of(cfg), "streamed")
        self.assertEqual([s["keep_vram"] for s in X.image_sections(cfg)], ["streamed", "streamed"])

    def test_an_unknown_choice_is_refused(self):
        with self.assertRaises(ValueError):
            X.set_image_vram(cfg_with(), "elastic")

    def test_no_images_section_is_said(self):
        self.assertEqual(X.set_image_vram({"args": []}, "streamed")["why"], "no images section")


class Streamed(unittest.TestCase):
    def test_the_text_model_stays_loaded_and_nothing_is_reserved(self):
        cfg = cfg_with()
        res = X.set_image_vram(cfg, "streamed", need=NEED)
        self.assertEqual((res["mib"], res["given"]), (0, 0))
        self.assertEqual([s["gpu_policy"] for s in X.image_sections(cfg)], ["keep", "keep"])
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "2048")     # a figure of the owner's: untouched

    def test_an_images_on_reserve_goes_back(self):
        cfg = cfg_with(reserve=str(X.IMAGE_RESERVE_MIB))
        res = X.set_image_vram(cfg, "streamed", need=NEED)
        self.assertEqual(res["given"], X.IMAGE_RESERVE_MIB - 512)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "512")

    def test_a_vision_reserve_stays(self):
        cfg = cfg_with(reserve="700")
        self.assertEqual(X.set_image_vram(cfg, "streamed", need=NEED)["given"], 0)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "700")


class Resident(unittest.TestCase):
    def test_the_engines_need_plus_its_reserve_is_kept_free(self):
        cfg = cfg_with()
        res = X.set_image_vram(cfg, "resident", need=NEED)
        self.assertEqual((res["mib"], res["flag"]), (12619 + 512, "--vram-reserve-mib"))
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), str(12619 + 512))
        self.assertEqual(X.image_reserve_of(cfg), 12619 + 512)

    def test_applied_again_it_is_the_same_figure_and_nothing_is_given_back(self):
        cfg = cfg_with()
        X.set_image_vram(cfg, "resident", need=NEED)
        again = X.set_image_vram(cfg, "resident", need=NEED)
        self.assertEqual((again["mib"], again["given"]), (12619 + 512, 0))
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), str(12619 + 512))

    def test_none_gives_the_owner_his_figure_back(self):
        cfg = cfg_with()
        X.set_image_vram(cfg, "resident", need=NEED)
        res = X.set_image_vram(cfg, "none", need=NEED)
        self.assertEqual(res["given"], 12619 + 512 - 2048)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "2048")
        self.assertEqual([s["gpu_policy"] for s in X.image_sections(cfg)], ["auto", "auto"])
        self.assertEqual(X.image_vram_of(cfg), "none")

    def test_a_later_card_of_a_layer_split(self):
        cfg = cfg_with()
        cfg["images"]["gpu_pci"] = B
        res = X.set_image_vram(cfg, "resident", need=NEED)
        self.assertEqual(res["flag"], "--vram-reserve-later-mib")
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-later-mib"), str(12619 + 512))

    def test_a_card_of_its_own_is_said(self):
        cfg = cfg_with()
        cfg["images"]["gpu_pci"] = "0000:0b:00.0"
        res = X.set_image_vram(cfg, "resident", need=NEED)
        self.assertIn("a card of its own", res["why"])
        self.assertEqual(res["mib"], 0)

    def test_no_answer_from_the_engine_falls_back_to_streamed(self):
        cfg = cfg_with()
        res = X.set_image_vram(cfg, "resident", need=None)
        self.assertIn("could not be asked", res["why"])
        self.assertEqual(X.image_vram_of(cfg), "streamed")
        self.assertEqual([s["gpu_policy"] for s in X.image_sections(cfg)], ["keep", "keep"])


class EveryConfig(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.configs = Path(self.dir.name)
        p = mock.patch.object(X, "CONFIGS", self.configs)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.dir.cleanup)

    def write(self, mid, cfg):
        (self.configs / f"{mid}.json").write_text(json.dumps(cfg))

    def read(self, mid):
        return json.loads((self.configs / f"{mid}.json").read_text())

    def test_only_the_configs_with_images_are_written(self):
        self.write("with-images", cfg_with())
        self.write("text-only", {"args": []})
        said = []
        self.assertTrue(X.images_vram("streamed", say=said.append))
        self.assertEqual(X.image_vram_of(self.read("with-images")), "streamed")
        self.assertEqual(self.read("text-only"), {"args": []})
        self.assertTrue(any("with-images" in line for line in said))
        self.assertTrue(any("text-only" in line for line in said) is False)

    def test_no_config_with_images_says_so(self):
        self.write("text-only", {"args": []})
        said = []
        self.assertFalse(X.images_vram("streamed", say=said.append))
        self.assertIn("no config has image generation", said[0])

    def test_a_config_named_skip_is_left_as_it_is(self):
        self.write("kept", cfg_with())
        self.write("other", cfg_with())
        self.assertTrue(X.images_vram("streamed", skip="kept", say=lambda _l: None))
        self.assertNotIn("keep_vram", self.read("kept")["images"])
        self.assertEqual(X.image_vram_of(self.read("other")), "streamed")

    def test_an_unknown_choice_writes_nothing(self):
        self.write("with-images", cfg_with())
        said = []
        self.assertFalse(X.images_vram("resident-ish", say=said.append))
        self.assertNotIn("keep_vram", self.read("with-images")["images"])


if __name__ == "__main__":
    unittest.main()
