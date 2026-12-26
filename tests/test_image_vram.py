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
    def test_the_text_model_stays_loaded_and_minimum_is_reserved(self):
        cfg = cfg_with()
        res = X.set_image_vram(cfg, "streamed", need=NEED)
        self.assertEqual((res["mib"], res["flag"], res["given"]), (2714 + 512, "--vram-reserve-mib", 0))
        self.assertEqual([s["gpu_policy"] for s in X.image_sections(cfg)], ["keep", "keep"])
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), str(2714 + 512))
        # Switching back to none restores the owner's 2048 MiB figure and auto policy
        back = X.set_image_vram(cfg, "none", need=NEED)
        self.assertEqual(back["given"], 2714 + 512 - 2048)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "2048")
        self.assertEqual([s["gpu_policy"] for s in X.image_sections(cfg)], ["auto", "auto"])

    def test_an_images_on_reserve_goes_back_on_none_and_updates_on_streamed(self):
        cfg = cfg_with(reserve=str(X.IMAGE_RESERVE_MIB), policy="keep")
        res = X.set_image_vram(cfg, "none", need=NEED)
        self.assertEqual(res["given"], X.IMAGE_RESERVE_MIB - 512)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "512")
        self.assertEqual([s["gpu_policy"] for s in X.image_sections(cfg)], ["auto", "auto"])
        cfg2 = cfg_with(reserve=str(X.IMAGE_RESERVE_MIB))
        res2 = X.set_image_vram(cfg2, "streamed", need=NEED)
        self.assertEqual(res2["mib"], 2714 + 512)
        self.assertEqual(X.arg_of(cfg2, "--vram-reserve-mib"), str(2714 + 512))

    def test_a_vision_reserve_stays_when_switching_to_none(self):
        cfg = cfg_with(reserve="700")
        X.set_image_vram(cfg, "streamed", need=NEED)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), str(2714 + 512))
        X.set_image_vram(cfg, "none", need=NEED)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "700")

    def test_an_owners_larger_reserve_is_kept(self):
        cfg = cfg_with(reserve="6000")
        res = X.set_image_vram(cfg, "streamed", need=NEED)
        self.assertEqual(res["mib"], 6000)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "6000")


class TensorHeadroom(unittest.TestCase):
    def test_resident_falls_back_to_streamed_when_tp_headroom_is_too_small(self):
        cfg = cfg_with(reserve="512")
        cfg["args"] = ["--tp-device", B, "--vram-reserve-mib", "512"]
        # Simulate 32 GB TP2 card with ~11 GiB free headroom: resident (13131 MiB) > 11000 MiB, streamed (3226 MiB) fits
        ft = {"fits": True, "free": 21 * (1 << 30), "need": 10 * (1 << 30) + 512 * (1 << 20),
              "reserve": 512 * (1 << 20), "experts": 10240, "best": 131072}
        with mock.patch.object(X, "tp_fit", return_value=ft):
            res = X.set_image_vram(cfg, "resident", need=NEED)
        self.assertEqual(X.image_vram_of(cfg), "streamed")
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), str(2714 + 512))
        self.assertIn("tensor parallel", res["why"])

    def test_resident_fits_on_large_vram_tp_cards(self):
        cfg = cfg_with(reserve="512")
        cfg["args"] = ["--tp-device", B, "--vram-reserve-mib", "512"]
        # Simulate 48 GB TP2 card with ~27 GiB free headroom: resident (13131 MiB) fits easily
        ft = {"fits": True, "free": 37 * (1 << 30), "need": 10 * (1 << 30) + 512 * (1 << 20),
              "reserve": 512 * (1 << 20), "experts": 10240, "best": 131072}
        with mock.patch.object(X, "tp_fit", return_value=ft):
            res = X.set_image_vram(cfg, "resident", need=NEED)
        self.assertEqual(X.image_vram_of(cfg), "resident")
        self.assertEqual(res["mib"], 12619 + 512)
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), str(12619 + 512))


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
        with mock.patch.object(X, "image_need_mib", return_value=NEED):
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
        with mock.patch.object(X, "image_need_mib", return_value=NEED):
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
