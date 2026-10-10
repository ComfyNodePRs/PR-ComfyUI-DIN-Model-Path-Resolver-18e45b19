from __future__ import annotations

from aiohttp import web
from server import PromptServer

from .resolver import ModelPathResolver

WEB_DIRECTORY = "./js"
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_RESOLVER = ModelPathResolver()
routes = PromptServer.instance.routes


def _get_node_input_values(node_type: str, widget_name: str):
    try:
        import nodes

        node_class = nodes.NODE_CLASS_MAPPINGS.get(node_type)
        if node_class is None:
            return None

        input_types = node_class.INPUT_TYPES()
        for section_name in ("required", "optional"):
            section = input_types.get(section_name, {})
            spec = section.get(widget_name)
            if not spec or not isinstance(spec, (tuple, list)):
                continue

            values = spec[0]
            if isinstance(values, (tuple, list)) and all(
                isinstance(value, str) for value in values
            ):
                return list(values)
    except Exception:
        return None

    return None


@routes.post("/mmpr/scan")
async def mmpr_scan(request):
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"error": "Request body must be JSON."}, status=400)

    items = payload.get("items", [])
    if not isinstance(items, list):
        return web.json_response({"error": "'items' must be a list."}, status=400)

    results = []
    for item in items:
        if not isinstance(item, dict):
            continue

        node_type = str(item.get("node_type", ""))
        widget_name = str(item.get("widget_name", ""))
        value = item.get("value", "")

        option_values = item.get("option_values")
        if (
            isinstance(option_values, list)
            and option_values
            and all(isinstance(value, str) for value in option_values)
        ):
            live_values = option_values
        else:
            live_values = _get_node_input_values(node_type, widget_name)

        resolution = _RESOLVER.scan_item(
            node_type=node_type,
            widget_name=widget_name,
            value=value,
            live_values=live_values,
        )

        if resolution.status in {"ignored", "ok"}:
            continue

        result = resolution.as_dict()
        result.update(
            {
                "node_id": item.get("node_id"),
                "node_type": node_type,
                "node_title": str(item.get("node_title", "")),
                "widget_name": widget_name,
                "widget_type": str(item.get("widget_type", "")),
            }
        )
        results.append(result)

    return web.json_response(
        {
            "results": results,
            "scanned": len(items),
            "issues": len(results),
        }
    )


@routes.post("/mmpr/rebuild")
async def mmpr_rebuild(_request):
    """
    Force a true disk rescan.

    DIN-MPR clears both its own lists and ComfyUI's filename-list cache.
    The next get_filename_list() call therefore runs ComfyUI's recursive
    directory search again. The user does not need to press R first.
    """
    _RESOLVER.clear()

    try:
        import folder_paths

        cache = getattr(folder_paths, "filename_list_cache", None)
        if isinstance(cache, dict):
            cache.clear()

        cache_helper = getattr(folder_paths, "cache_helper", None)
        if cache_helper is not None and hasattr(cache_helper, "clear"):
            cache_helper.clear()
    except Exception:
        pass

    return web.json_response(
        {
            "ok": True,
            "disk_rescan": True,
            "message": "DIN-MPR and ComfyUI filename caches cleared; next scan reads model directories.",
        }
    )


__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
