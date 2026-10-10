from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class FakeFolderPaths(types.ModuleType):
    def __init__(self):
        super().__init__("folder_paths")
        self.folder_names_and_paths = {
            "loras": (["X:/models/loras"], {".safetensors"}),
            "checkpoints": (["X:/models/checkpoints"], {".safetensors"}),
            "vae": (["X:/models/vae"], {".safetensors"}),
            "frame_interpolation_models": (["X:/models/frame_interpolation"], {".safetensors"}),
            "diffusion_models": (["X:/models/diffusion_models"], {".safetensors"}),
        }
        self.data = {name: [] for name in self.folder_names_and_paths}
        self.roots = {name: [] for name in self.folder_names_and_paths}
        self.models_dir = ""
        self.filename_list_cache = {"dummy": "cached"}

        class Helper:
            def __init__(self):
                self.cleared = False
            def clear(self):
                self.cleared = True

        self.cache_helper = Helper()

    @staticmethod
    def map_legacy(name):
        return {"unet": "diffusion_models", "clip": "text_encoders"}.get(name, name)

    def get_filename_list(self, name):
        return list(self.data[self.map_legacy(name)])

    def get_folder_paths(self, name):
        return list(getattr(self, "roots", {}).get(self.map_legacy(name), []))


fake = FakeFolderPaths()
sys.modules["folder_paths"] = fake

spec = importlib.util.spec_from_file_location("din_mpr_resolver", ROOT / "resolver.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = module
spec.loader.exec_module(module)
ModelPathResolver = module.ModelPathResolver


def new_resolver(**groups):
    for key in fake.data:
        fake.data[key] = []
    for key in fake.roots:
        fake.roots[key] = []
    fake.models_dir = ""
    for key, values in groups.items():
        fake.data[key] = list(values)
    return ModelPathResolver()


def test_video_format_is_ignored():
    resolver = new_resolver()
    result = resolver.scan_item(
        node_type="VHS_VideoCombine",
        widget_name="format",
        value="video/h264-mp4",
    )
    assert result.status == "ignored"


def test_existing_exact_path_is_ok():
    resolver = new_resolver(loras=[r"z-image\DarkB ZIT lora.safetensors"])
    result = resolver.resolve(r"z-image\DarkB ZIT lora.safetensors", "loras")
    assert result.status == "ok"


def test_single_exact_filename_in_subdir_resolves():
    resolver = new_resolver(loras=[r"moved\deeper\same.safetensors"])
    result = resolver.resolve(r"z-image\same.safetensors", "loras")
    assert result.status == "resolved"
    assert result.recommended == r"moved\deeper\same.safetensors"


def test_multiple_exact_filenames_show_all_candidates():
    resolver = new_resolver(
        loras=[
            r"z-image\a\same.safetensors",
            r"z-image\b\same.safetensors",
            r"wan\same.safetensors",
        ]
    )
    result = resolver.resolve(r"z-image\same.safetensors", "loras")
    assert result.status == "ambiguous"
    assert len(result.candidates) == 3


def test_no_fuzzy_filename_substitution():
    resolver = new_resolver(loras=[r"z-image\foo-v2.safetensors"])
    result = resolver.resolve(r"z-image\foo.safetensors", "loras")
    assert result.status == "unresolved"


def test_unknown_group_searches_all_registered_groups():
    resolver = new_resolver(
        frame_interpolation_models=[r"film_net_fp16.safetensors"]
    )
    result = resolver.resolve("film_net_fp16.safetensors", None)
    assert result.status == "resolved"
    assert result.category == "frame_interpolation_models"
    assert result.recommended == r"film_net_fp16.safetensors"


def test_unknown_group_multiple_groups_are_ambiguous():
    resolver = new_resolver(
        loras=[r"shared.safetensors"],
        frame_interpolation_models=[r"sub\shared.safetensors"],
    )
    result = resolver.resolve("shared.safetensors", None)
    assert result.status == "ambiguous"
    assert len(result.candidate_details) == 2


def test_known_group_can_report_exact_file_in_other_group():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as temp:
        models = Path(temp) / "models"
        lora_root = models / "loras"
        frame_root = models / "frame_interpolation_models"
        lora_root.mkdir(parents=True)
        frame_root.mkdir(parents=True)
        (frame_root / "film_net_fp16.safetensors").write_bytes(b"test")

        resolver = new_resolver(loras=[], frame_interpolation_models=[])
        fake.models_dir = str(models)
        fake.roots["loras"] = [str(lora_root)]
        fake.roots["frame_interpolation_models"] = [str(frame_root)]
        result = resolver.resolve("film_net_fp16.safetensors", "loras")
        assert result.status == "misplaced"
        assert result.search_tier == "exact_filename_wrong_model_directory"


def test_live_combo_can_identify_custom_group():
    resolver = new_resolver(
        frame_interpolation_models=[
            r"rife47.safetensors",
            r"rife49.safetensors",
            r"film_net_fp16.safetensors",
        ]
    )
    category = resolver.infer_category(
        node_type="LoadFrameInterpolationModel",
        widget_name="model_name",
        live_values=[r"rife47.safetensors", r"rife49.safetensors"],
    )
    assert category == "frame_interpolation_models"


def test_large_family_library_keeps_exact_match_logic():
    paths = [fr"wan\wan_{index:04d}.safetensors" for index in range(1000)]
    paths += [fr"qwen\qwen_{index:03d}.safetensors" for index in range(100)]
    paths += [fr"z-image\zimage_{index:03d}.safetensors" for index in range(50)]
    paths += [r"z-image\wanted.safetensors"]

    resolver = new_resolver(loras=paths)
    result = resolver.resolve(r"old-folder\wanted.safetensors", "loras")
    assert result.status == "resolved"
    assert result.recommended == r"z-image\wanted.safetensors"



def test_known_category_recursively_scans_physical_subdirs():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp:
        vae_root = Path(temp) / "vae"
        h3 = vae_root / "H3"
        h3.mkdir(parents=True)
        target = h3 / "minimax_h3_audio_vae_fp32.safetensors"
        target.write_bytes(b"test")

        resolver = new_resolver(vae=[])
        fake.roots["vae"] = [str(vae_root)]

        result = resolver.resolve("minimax_h3_audio_vae_fp32.safetensors", "vae")
        assert result.status == "resolved"
        assert result.category == "vae"
        assert result.recommended.replace("/", "\\") == r"H3\minimax_h3_audio_vae_fp32.safetensors"


def test_separator_equivalent_filename_matches_in_expected_group():
    resolver = new_resolver(loras=[r"H3\minimax-h3-fl2va-int8_convrot.safetensors"])
    result = resolver.resolve(r"minimax_h3_fl2va_int8_convrot.safetensors", "loras")
    assert result.status == "resolved"
    assert result.match_mode == "separator_equivalent"
    assert result.recommended == r"H3\minimax-h3-fl2va-int8_convrot.safetensors"


def test_exact_filename_beats_separator_equivalent_match():
    resolver = new_resolver(loras=[
        r"A\minimax_h3_fl2va_int8_convrot.safetensors",
        r"B\minimax-h3-fl2va-int8_convrot.safetensors",
    ])
    result = resolver.resolve(r"minimax_h3_fl2va_int8_convrot.safetensors", "loras")
    assert result.status == "resolved"
    assert result.match_mode == "exact"
    assert result.recommended == r"A\minimax_h3_fl2va_int8_convrot.safetensors"


def test_wrong_model_directory_returns_misplaced_with_folder_path():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as temp:
        models = Path(temp) / "models"
        lora_root = models / "loras"
        vae_root = models / "vae"
        lora_root.mkdir(parents=True)
        wrong = vae_root / "H3"
        wrong.mkdir(parents=True)
        target = wrong / "misplaced_model.safetensors"
        target.write_bytes(b"test")

        resolver = new_resolver(loras=[], vae=[])
        fake.models_dir = str(models)
        fake.roots["loras"] = [str(lora_root)]
        fake.roots["vae"] = [str(vae_root)]
        result = resolver.resolve("misplaced_model.safetensors", "loras")
        assert result.status == "misplaced"
        assert result.misplaced is True
        assert result.expected_category == "loras"
        payload = result.as_dict()
        detail = payload["candidate_details"][0]
        assert Path(detail["directory"]).resolve() == wrong.resolve()
        assert Path(detail["full_path"]).resolve() == target.resolve()


TESTS = [
    test_video_format_is_ignored,
    test_existing_exact_path_is_ok,
    test_single_exact_filename_in_subdir_resolves,
    test_multiple_exact_filenames_show_all_candidates,
    test_no_fuzzy_filename_substitution,
    test_unknown_group_searches_all_registered_groups,
    test_unknown_group_multiple_groups_are_ambiguous,
    test_known_group_can_report_exact_file_in_other_group,
    test_live_combo_can_identify_custom_group,
    test_large_family_library_keeps_exact_match_logic,
    test_known_category_recursively_scans_physical_subdirs,
    test_separator_equivalent_filename_matches_in_expected_group,
    test_exact_filename_beats_separator_equivalent_match,
    test_wrong_model_directory_returns_misplaced_with_folder_path,
]


def main():
    failures = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {test.__name__}: {exc!r}")

    print()
    print(f"{len(TESTS) - failures}/{len(TESTS)} tests passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
