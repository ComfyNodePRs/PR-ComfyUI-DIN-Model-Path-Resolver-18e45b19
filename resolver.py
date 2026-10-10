from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable

import folder_paths


MODEL_EXTENSIONS = {
    ".safetensors",
    ".sft",
    ".ckpt",
    ".pt",
    ".pt2",
    ".pth",
    ".bin",
    ".pkl",
    ".gguf",
    ".onnx",
}

WIDGET_HINTS = (
    (("lora",), "loras"),
    (("checkpoint", "ckpt"), "checkpoints"),
    (("clip_vision",), "clip_vision"),
    (("text_encoder", "textencoder"), "text_encoders"),
    (("control_net", "controlnet"), "controlnet"),
    (("upscale_model", "upscaler"), "upscale_models"),
    (("vae",), "vae"),
    (("unet", "diffusion_model", "diffusionmodel"), "diffusion_models"),
)

NODE_HINTS = (
    (("loraloader", "lora loader"), "loras"),
    (("checkpointloader", "checkpoint loader"), "checkpoints"),
    (("clipvisionloader", "clip vision loader"), "clip_vision"),
    (("cliploader", "dualclip", "tripleclip", "textencoder"), "text_encoders"),
    (("vaeloader", "vae loader"), "vae"),
    (("controlnetloader", "controlnet loader"), "controlnet"),
    (("upscalemodelloader", "upscale model loader"), "upscale_models"),
    (("unetloader", "diffusionmodelloader", "diffusion model loader"), "diffusion_models"),
)


def _norm(value: str) -> str:
    value = str(value or "").strip().replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    value = os.path.normpath(value).replace("\\", "/")
    return "" if value == "." else value.lstrip("/")


def _fold(value: str) -> str:
    return _norm(value).casefold()


def _basename(value: str) -> str:
    return PurePosixPath(_norm(value)).name


def _dirname(value: str) -> str:
    parent = str(PurePosixPath(_norm(value)).parent)
    return "" if parent == "." else parent


def _suffix(value: str) -> str:
    return PurePosixPath(_norm(value)).suffix.casefold()


def _separator_key(value: str) -> str:
    """Normalize only filename separators: hyphen and underscore are equivalent."""
    name = _basename(value)
    suffix = PurePosixPath(name).suffix.casefold()
    stem = name[:-len(suffix)] if suffix else name
    # One separator character may differ: '-' <-> '_'. Repeated runs collapse.
    stem = re.sub(r"[-_]+", "_", stem.casefold()).strip("_")
    return f"{stem}{suffix}"


def _looks_like_model_value(value: Any) -> bool:
    """
    Only recognized model-file extensions count.

    A slash by itself is NOT sufficient. This intentionally ignores ordinary
    combo values such as "video/h264-mp4".
    """
    return isinstance(value, str) and bool(value.strip()) and _suffix(value) in MODEL_EXTENSIONS


def _friendly_category(category: str | None) -> str:
    if not category:
        return "Unknown"
    names = {
        "loras": "LoRA",
        "checkpoints": "Checkpoint",
        "vae": "VAE",
        "diffusion_models": "Diffusion Model / UNET",
        "text_encoders": "Text Encoder",
        "clip_vision": "CLIP Vision",
        "controlnet": "ControlNet",
        "upscale_models": "Upscale Model",
    }
    return names.get(category, category.replace("_", " ").title())


@dataclass(frozen=True)
class Resolution:
    status: str
    requested: str
    category: str | None
    candidates: tuple[str, ...] = ()
    candidate_details: tuple[tuple[str, str], ...] = ()
    recommended: str | None = None
    search_tier: str | None = None
    reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    match_mode: str | None = None
    misplaced: bool = False
    expected_category: str | None = None

    def as_dict(self) -> dict[str, Any]:
        rich = self.diagnostics.get("rich_candidate_details")
        return {
            "status": self.status,
            "requested": self.requested,
            "category": self.category,
            "category_label": _friendly_category(self.category),
            "match_mode": self.match_mode,
            "misplaced": self.misplaced,
            "expected_category": self.expected_category,
            "expected_category_label": _friendly_category(self.expected_category),
            "candidates": list(self.candidates),
            "candidate_details": rich or [
                {
                    "category": category,
                    "category_label": _friendly_category(category),
                    "path": path,
                    "full_path": "",
                    "directory": "",
                }
                for category, path in self.candidate_details
            ],
            "recommended": self.recommended,
            "search_tier": self.search_tier,
            "reason": self.reason,
            "diagnostics": dict(self.diagnostics),
        }


class ModelPathResolver:
    """
    Resolve stale ComfyUI model paths using exact filenames only.

    Rules:
      * Non-model strings are ignored.
      * If the full saved path exists, no issue is reported.
      * If one exact filename match exists in the expected model group, use it.
      * If multiple exact filename matches exist, show every one to the user.
      * If the model group is unknown, search every registered model group.
      * Never fuzzy-substitute a different filename.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._category_cache: dict[str, tuple[str, ...]] = {}
        self._signature_cache: dict[str, frozenset[str]] = {}

    def clear(self) -> None:
        with self._lock:
            self._category_cache.clear()
            self._signature_cache.clear()

    def categories(self) -> tuple[str, ...]:
        names: list[str] = []
        registry = getattr(folder_paths, "folder_names_and_paths", {})

        for name, spec in registry.items():
            mapped = folder_paths.map_legacy(name) if hasattr(folder_paths, "map_legacy") else name
            if mapped in {"custom_nodes", "configs"}:
                continue

            extensions = set()
            if isinstance(spec, (tuple, list)) and len(spec) > 1:
                try:
                    extensions = {str(ext).casefold() for ext in spec[1]}
                except Exception:
                    extensions = set()

            # Prefer groups whose declared file types can actually be models.
            declared_model_group = bool(extensions & MODEL_EXTENSIONS)

            try:
                values = self.files(mapped)
            except Exception:
                continue

            contains_model_files = any(_suffix(value) in MODEL_EXTENSIONS for value in values)

            if declared_model_group or contains_model_files or mapped in {
                "checkpoints",
                "loras",
                "vae",
                "text_encoders",
                "diffusion_models",
                "clip_vision",
                "controlnet",
                "upscale_models",
            }:
                names.append(mapped)

        return tuple(sorted(set(names)))

    def files(self, category: str) -> tuple[str, ...]:
        mapped = folder_paths.map_legacy(category) if hasattr(folder_paths, "map_legacy") else category
        with self._lock:
            cached = self._category_cache.get(mapped)
            if cached is not None:
                return cached

        # Keep ComfyUI's exact option string, including Windows separators.
        values = tuple(str(v) for v in folder_paths.get_filename_list(mapped))
        with self._lock:
            self._category_cache[mapped] = values
        return values


    def _category_roots(self, category: str) -> tuple[str, ...]:
        """
        Return every physical directory registered for a ComfyUI model group.

        This includes extra_model_paths.yaml roots.  We use these roots for a
        true recursive disk scan so a model can be found even when ComfyUI's
        filename cache or a custom node's combo list is stale/incomplete.
        """
        mapped = folder_paths.map_legacy(category) if hasattr(folder_paths, "map_legacy") else category
        try:
            roots = folder_paths.get_folder_paths(mapped)
        except Exception:
            roots = []

        clean = []
        seen = set()
        for root in roots or []:
            root = os.path.abspath(str(root))
            key = os.path.normcase(root)
            if key not in seen and os.path.isdir(root):
                seen.add(key)
                clean.append(root)
        return tuple(clean)

    def _disk_filename_matches(
        self,
        requested: str,
        categories: Iterable[str],
        *,
        separator_equivalent: bool = False,
    ) -> list[dict[str, str]]:
        target_name = _basename(requested)
        if not target_name:
            return []

        target_fold = target_name.casefold()
        target_sep = _separator_key(target_name)
        matches: list[dict[str, str]] = []

        for category in categories:
            for root in self._category_roots(category):
                try:
                    for dirpath, _dirnames, filenames in os.walk(root):
                        for filename in filenames:
                            matched = (
                                _separator_key(filename) == target_sep
                                if separator_equivalent
                                else filename.casefold() == target_fold
                            )
                            if not matched:
                                continue
                            full = os.path.abspath(os.path.join(dirpath, filename))
                            rel = os.path.relpath(full, root)
                            matches.append({
                                "category": category,
                                "path": rel,
                                "full_path": full,
                                "directory": os.path.dirname(full),
                                "root": os.path.abspath(root),
                            })
                except OSError:
                    continue

        unique: dict[tuple[str, str], dict[str, str]] = {}
        for item in matches:
            unique[(item["category"].casefold(), _fold(item["path"]))] = item
        return list(unique.values())

    def _all_model_roots(self) -> tuple[str, ...]:
        roots: list[str] = []
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir and os.path.isdir(str(models_dir)):
            roots.append(os.path.abspath(str(models_dir)))
        for category in self.categories():
            roots.extend(self._category_roots(category))

        seen: set[str] = set()
        clean: list[str] = []
        for root in roots:
            key = os.path.normcase(os.path.abspath(root))
            if key in seen:
                continue
            seen.add(key)
            clean.append(os.path.abspath(root))
        return tuple(clean)

    def _global_disk_filename_matches(
        self,
        requested: str,
        *,
        separator_equivalent: bool = False,
    ) -> list[dict[str, str]]:
        """Search all registered model roots and models_dir recursively."""
        target_name = _basename(requested)
        if not target_name:
            return []
        target_fold = target_name.casefold()
        target_sep = _separator_key(target_name)

        category_roots: list[tuple[str, str]] = []
        for category in self.categories():
            for root in self._category_roots(category):
                category_roots.append((category, os.path.abspath(root)))

        results: list[dict[str, str]] = []
        for root in self._all_model_roots():
            try:
                for dirpath, _dirnames, filenames in os.walk(root):
                    for filename in filenames:
                        matched = (
                            _separator_key(filename) == target_sep
                            if separator_equivalent
                            else filename.casefold() == target_fold
                        )
                        if not matched:
                            continue
                        full = os.path.abspath(os.path.join(dirpath, filename))
                        category = "unknown"
                        rel = os.path.relpath(full, root)

                        containing: list[tuple[int, str, str]] = []
                        for cat, cat_root in category_roots:
                            try:
                                common = os.path.commonpath([full, cat_root])
                            except ValueError:
                                continue
                            if os.path.normcase(common) == os.path.normcase(cat_root):
                                containing.append((len(cat_root), cat, cat_root))
                        if containing:
                            _, category, cat_root = max(containing)
                            rel = os.path.relpath(full, cat_root)

                        results.append({
                            "category": category,
                            "path": rel,
                            "full_path": full,
                            "directory": os.path.dirname(full),
                            "root": root,
                        })
            except OSError:
                continue

        unique: dict[str, dict[str, str]] = {}
        for item in results:
            unique[os.path.normcase(item["full_path"])] = item
        return list(unique.values())

    def _signature(self, category: str) -> frozenset[str]:
        with self._lock:
            cached = self._signature_cache.get(category)
            if cached is not None:
                return cached
        signature = frozenset(_fold(v) for v in self.files(category))
        with self._lock:
            self._signature_cache[category] = signature
        return signature

    def infer_category(
        self,
        node_type: str,
        widget_name: str,
        live_values: Iterable[str] | None = None,
    ) -> str | None:
        candidate_categories = self.categories()

        if live_values is not None:
            sample = frozenset(
                _fold(v)
                for v in live_values
                if isinstance(v, str) and _looks_like_model_value(v)
            )
            if sample:
                exact = [
                    category
                    for category in candidate_categories
                    if sample == self._signature(category)
                ]
                if len(exact) == 1:
                    return exact[0]

                scored: list[tuple[float, int, str]] = []
                for category in candidate_categories:
                    sig = self._signature(category)
                    if not sig:
                        continue
                    overlap = len(sample & sig)
                    if overlap == 0:
                        continue
                    precision = overlap / len(sample)
                    recall = overlap / len(sig)
                    score = (precision * 0.8) + (recall * 0.2)
                    scored.append((score, overlap, category))

                scored.sort(reverse=True)
                if scored:
                    best = scored[0]
                    second = scored[1] if len(scored) > 1 else None
                    if best[0] >= 0.70 and (second is None or best[0] > second[0] + 0.10):
                        return best[2]

        widget_key = (widget_name or "").casefold().replace("-", "_").replace(" ", "_")
        for needles, category in WIDGET_HINTS:
            if any(needle in widget_key for needle in needles) and category in candidate_categories:
                return category

        node_key = (node_type or "").casefold()
        for needles, category in NODE_HINTS:
            if any(needle in node_key for needle in needles) and category in candidate_categories:
                return category

        return None

    def _filename_matches(
        self,
        requested: str,
        categories: Iterable[str],
        *,
        separator_equivalent: bool = False,
    ) -> list[dict[str, str]]:
        target_name = _basename(requested)
        if not target_name:
            return []
        target_fold = target_name.casefold()
        target_sep = _separator_key(target_name)
        categories = tuple(categories)
        matches: list[dict[str, str]] = []

        for category in categories:
            try:
                values = self.files(category)
            except Exception:
                values = ()
            for path in values:
                filename = _basename(path)
                matched = (
                    _separator_key(filename) == target_sep
                    if separator_equivalent
                    else filename.casefold() == target_fold
                )
                if matched:
                    matches.append({
                        "category": category,
                        "path": path,
                        "full_path": "",
                        "directory": "",
                        "root": "",
                    })

        matches.extend(self._disk_filename_matches(
            requested,
            categories,
            separator_equivalent=separator_equivalent,
        ))

        unique: dict[tuple[str, str], dict[str, str]] = {}
        for item in matches:
            key = (item["category"].casefold(), _fold(item["path"]))
            current = unique.get(key)
            if current is None or (not current.get("full_path") and item.get("full_path")):
                unique[key] = item
        return list(unique.values())

    @staticmethod
    def _sort_matches(
        requested: str,
        matches: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        typed_dir = _fold(_dirname(requested))
        def rank(item: dict[str, str]):
            category = item.get("category", "")
            path = item.get("path", "")
            parent = _fold(_dirname(path))
            if typed_dir and (parent == typed_dir or parent.startswith(typed_dir + "/")):
                tier = 0
            elif not parent:
                tier = 1
            else:
                tier = 2
            return (tier, category.casefold(), _fold(path), path)
        return sorted(matches, key=rank)

    def _resolution_from_matches(
        self,
        requested: str,
        matches: list[dict[str, str]],
        *,
        category: str | None,
        search_tier: str,
        diagnostics: dict[str, Any],
        match_mode: str = "exact",
        misplaced: bool = False,
        expected_category: str | None = None,
    ) -> Resolution:
        ordered = self._sort_matches(requested, matches)
        diagnostics = dict(diagnostics)
        diagnostics["rich_candidate_details"] = [
            {
                "category": item.get("category", ""),
                "category_label": _friendly_category(item.get("category", "")),
                "path": item.get("path", ""),
                "full_path": item.get("full_path", ""),
                "directory": item.get("directory", ""),
                "root": item.get("root", ""),
            }
            for item in ordered
        ]
        details = tuple((item.get("category", ""), item.get("path", "")) for item in ordered)
        paths = tuple(item.get("path", "") for item in ordered)

        if len(ordered) == 1:
            item = ordered[0]
            return Resolution(
                status="misplaced" if misplaced else "resolved",
                requested=_norm(requested),
                category=category or item.get("category") or None,
                candidates=(item.get("path", ""),),
                candidate_details=details,
                recommended=None if misplaced else item.get("path", ""),
                search_tier=search_tier,
                diagnostics=diagnostics,
                match_mode=match_mode,
                misplaced=misplaced,
                expected_category=expected_category,
                reason=("matching file found outside the expected model category" if misplaced else None),
            )

        return Resolution(
            status="misplaced" if misplaced else "ambiguous",
            requested=_norm(requested),
            category=category,
            candidates=paths,
            candidate_details=details,
            recommended=None,
            search_tier=search_tier,
            reason=(
                f"{len(ordered)} matching files found outside the expected model category"
                if misplaced else
                f"{len(ordered)} matching filename matches found"
            ),
            diagnostics=diagnostics,
            match_mode=match_mode,
            misplaced=misplaced,
            expected_category=expected_category,
        )

    def resolve(self, requested: str, category: str | None) -> Resolution:
        requested_norm = _norm(requested)
        categories = self.categories()
        diagnostics = {
            "registered_model_groups": len(categories),
            "groups_checked": list(categories),
            "recursive_disk_scan": True,
        }

        if not requested_norm:
            return Resolution(status="ignored", requested=requested_norm, category=category,
                              reason="empty value", diagnostics=diagnostics)
        if not _looks_like_model_value(requested_norm):
            return Resolution(status="ignored", requested=requested_norm, category=category,
                              reason="value is not a recognized model filename", diagnostics=diagnostics)

        if category is not None:
            try:
                files = self.files(category)
            except Exception as exc:
                return Resolution(status="error", requested=requested_norm, category=category,
                                  reason=f"could not read model group: {exc}", diagnostics=diagnostics)

            requested_fold = _fold(requested_norm)
            exact_paths = [path for path in files if _fold(path) == requested_fold]
            if exact_paths:
                chosen = sorted(exact_paths, key=lambda p: (_fold(p), p))[0]
                return Resolution(status="ok", requested=requested_norm, category=category,
                                  candidates=(chosen,), candidate_details=((category, chosen),),
                                  recommended=chosen, search_tier="exact_path", diagnostics=diagnostics,
                                  match_mode="exact")

            # Exact filename in the expected category wins.
            matches = self._filename_matches(requested_norm, (category,), separator_equivalent=False)
            if matches:
                return self._resolution_from_matches(
                    requested_norm, matches, category=category,
                    search_tier="exact_filename_in_model_group", diagnostics=diagnostics,
                    match_mode="exact")

            # Convenience fallback: '-' and '_' are interchangeable separators.
            matches = self._filename_matches(requested_norm, (category,), separator_equivalent=True)
            if matches:
                return self._resolution_from_matches(
                    requested_norm, matches, category=category,
                    search_tier="separator_equivalent_in_model_group", diagnostics=diagnostics,
                    match_mode="separator_equivalent")

            # If the proper category failed, search every model directory. Do not
            # silently use a misplaced file; tell the user where it is instead.
            found = self._global_disk_filename_matches(requested_norm, separator_equivalent=False)
            found = [item for item in found if item.get("category") != category]
            if found:
                diagnostics["expected_group"] = category
                diagnostics["note"] = "file found outside the expected model directory"
                return self._resolution_from_matches(
                    requested_norm, found, category=None,
                    search_tier="exact_filename_wrong_model_directory", diagnostics=diagnostics,
                    match_mode="exact", misplaced=True, expected_category=category)

            found = self._global_disk_filename_matches(requested_norm, separator_equivalent=True)
            found = [item for item in found if item.get("category") != category]
            if found:
                diagnostics["expected_group"] = category
                diagnostics["note"] = "separator-equivalent file found outside the expected model directory"
                return self._resolution_from_matches(
                    requested_norm, found, category=None,
                    search_tier="separator_equivalent_wrong_model_directory", diagnostics=diagnostics,
                    match_mode="separator_equivalent", misplaced=True, expected_category=category)

            return Resolution(status="unresolved", requested=requested_norm, category=category,
                              reason="no matching filename found in the expected model group or elsewhere in the model library",
                              diagnostics=diagnostics)

        # Unknown category: exact across all categories, then separator equivalent.
        matches = self._filename_matches(requested_norm, categories, separator_equivalent=False)
        if matches:
            return self._resolution_from_matches(
                requested_norm, matches, category=None,
                search_tier="exact_filename_all_model_groups", diagnostics=diagnostics,
                match_mode="exact")
        matches = self._filename_matches(requested_norm, categories, separator_equivalent=True)
        if matches:
            return self._resolution_from_matches(
                requested_norm, matches, category=None,
                search_tier="separator_equivalent_all_model_groups", diagnostics=diagnostics,
                match_mode="separator_equivalent")

        return Resolution(status="unknown_category", requested=requested_norm, category=None,
                          reason="model group could not be identified and no matching filename was found",
                          diagnostics=diagnostics)

    def scan_item(
        self,
        *,
        node_type: str,
        widget_name: str,
        value: Any,
        live_values: Iterable[str] | None = None,
    ) -> Resolution:
        if not _looks_like_model_value(value):
            return Resolution(
                status="ignored",
                requested=str(value or ""),
                category=None,
                reason="value is not a recognized model filename",
            )

        category = self.infer_category(node_type, widget_name, live_values)
        return self.resolve(str(value), category)
