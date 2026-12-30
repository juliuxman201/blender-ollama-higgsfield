bl_info = {
    "name": "Higgsfield Blocking Prompt Bridge (Ollama / DeepSeek)",
    "author": "Julio Marquez (juliuxman)",
    "version": (1, 0, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar > Higgsfield",
    "description": (
        "Exports Blender 5.2 camera, blocking, lighting, and Depth/Mist metadata "
        "to JSON and calls local DeepSeek (Ollama or LM Studio) to generate "
        "shot-consistent Higgsfield technical prompts."
    ),
    "category": "Render",
}

import json
import math
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import bpy
    from mathutils import Vector

    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False


DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "deepseek-r1:8b"
AVAILABLE_MODELS = [
    ("deepseek-r1:8b", "deepseek-r1:8b (Optimal 16GB)", "5.2 GB Q4_K_M — fast and safe alongside Blender 5.2 on 16GB RAM"),
    ("deepseek-coder-v2:16b", "deepseek-coder-v2:16b (Tight 16GB)", "8.9 GB Q4_0 — fast JSON, tight memory when Blender is open"),
    ("deepseek-r1:14b", "deepseek-r1:14b (Tight 16GB)", "9.0 GB — deeper reasoning, tight memory when Blender is open"),
]


# ---------------------------------------------------------------------------
# Pure Python Helpers (HTTP, JSON parsing, Memory unload)
# ---------------------------------------------------------------------------

def _strip_thinking_and_fences(raw_text: str) -> str:
    """Remove DeepSeek-R1 <think>...</think> blocks and markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM text, tolerating extra prose around braces."""
    cleaned = _strip_thinking_and_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])

    raise ValueError("LLM response did not contain a valid JSON object.")


def _post_json(url: str, payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    """Send an HTTP POST JSON request using only Python stdlib."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer ollama",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def unload_ollama_model(model: str, base_url: str = DEFAULT_BASE_URL, timeout: int = 20) -> Tuple[bool, str]:
    """
    Free unified memory on Apple Silicon by unloading the active Ollama model.
    Equivalent to running: ollama stop <model>
    """
    root_url = base_url.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[:-3]

    endpoint = f"{root_url}/api/generate"
    payload = {
        "model": model,
        "prompt": "",
        "keep_alive": 0,
        "stream": False,
    }
    try:
        _post_json(endpoint, payload, timeout=timeout)
        return True, f"Unloaded '{model}' from memory."
    except urllib.error.URLError as exc:
        return False, f"Could not unload '{model}' (is Ollama running?): {exc}"
    except Exception as exc:
        return False, f"Failed to unload '{model}': {exc}"


def build_higgsfield_messages(blocking_data: Dict[str, Any], style_brief: str) -> List[Dict[str, str]]:
    """Construct system and user messages for technical Higgsfield prompt synthesis."""
    system_prompt = (
        "You are a senior VFX supervisor and cinematographer translating Blender 5.2 "
        "blocking telemetry into photorealistic image/video dressing prompts for Higgsfield AI "
        "or local ComfyUI ControlNet/Wan pipelines.\n"
        "Strict rules:\n"
        "1. Write all prompt fields in precise, technical English.\n"
        "2. Anchor perspective, compression, depth of field, and framing directly to the exported "
        "focal length (mm), horizontal FOV, sensor width, f-stop, and object distances (meters).\n"
        "3. Preserve exact spatial layout and lighting direction/temperature cues from the blocking data.\n"
        "4. Include atmospheric cues derived from Mist/Depth/Z passes and world settings so multiple "
        "shots stay visually coherent.\n"
        "5. Return ONLY a single valid JSON object with no markdown fences and no extra commentary.\n"
        "Required JSON schema:\n"
        "{\n"
        '  "shot_id": "string",\n'
        '  "lens_summary": "string",\n'
        '  "camera_distance_notes": "string",\n'
        '  "atmosphere_notes": "string",\n'
        '  "positive_prompt_en": "string",\n'
        '  "negative_prompt_en": "string",\n'
        '  "higgsfield_camera_motion": "string",\n'
        '  "continuity_anchors": ["string", "string"],\n'
        '  "compositing_exr_notes": "string"\n'
        "}"
    )

    user_payload = {
        "style_and_production_brief": style_brief.strip() or (
            "Photorealistic live-action VFX plate dressing with tactile materials, "
            "grounded shadows, filmic exposure, and strict geometric adherence to the 3D blocking pass."
        ),
        "blender_blocking_json": blocking_data,
    }

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, indent=2)},
    ]


def request_higgsfield_prompt(
    blocking_data: Dict[str, Any],
    style_brief: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.35,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Call Ollama or LM Studio (/v1/chat/completions) and parse the prompt JSON."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": build_higgsfield_messages(blocking_data, style_brief),
        "temperature": temperature,
        "stream": False,
    }
    response = _post_json(endpoint, payload, timeout=timeout)
    content = response["choices"][0]["message"]["content"]
    result = _extract_json_object(content)
    result["_meta"] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "endpoint": endpoint,
    }
    return result


# ---------------------------------------------------------------------------
# Blender 5.2 Scene Extraction
# ---------------------------------------------------------------------------

def _round_vec(values, digits: int = 3) -> List[float]:
    return [round(float(v), digits) for v in values]


def _classify_distance(distance_m: float) -> str:
    if distance_m < 1.5:
        return "extreme_close"
    if distance_m < 3.5:
        return "close"
    if distance_m < 8.0:
        return "medium"
    if distance_m < 20.0:
        return "far"
    return "background"


def _classify_lens(lens_mm: float, sensor_width_mm: float) -> str:
    equiv_35mm = lens_mm * (36.0 / max(sensor_width_mm, 1.0))
    if equiv_35mm <= 24:
        return "ultra_wide"
    if equiv_35mm <= 35:
        return "wide"
    if equiv_35mm <= 60:
        return "standard"
    if equiv_35mm <= 105:
        return "short_telephoto"
    return "telephoto"


def _extract_camera_data(scene) -> Dict[str, Any]:
    cam_obj = scene.camera
    if cam_obj is None or cam_obj.type != "CAMERA":
        raise RuntimeError("No active camera found in the current Blender scene.")

    cam_data = cam_obj.data
    cam_loc = cam_obj.matrix_world.translation
    cam_rot = cam_obj.matrix_world.to_euler("XYZ")
    cam_forward = cam_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    fov_h_deg = math.degrees(2.0 * math.atan((cam_data.sensor_width * 0.5) / max(cam_data.lens, 0.001)))

    focus_distance = float(cam_data.dof.focus_distance)
    if cam_data.dof.focus_object is not None:
        focus_distance = (cam_data.dof.focus_object.matrix_world.translation - cam_loc).length

    return {
        "name": cam_obj.name,
        "lens_mm": round(float(cam_data.lens), 2),
        "lens_class": _classify_lens(float(cam_data.lens), float(cam_data.sensor_width)),
        "sensor_width_mm": round(float(cam_data.sensor_width), 2),
        "horizontal_fov_deg": round(fov_h_deg, 2),
        "clip_start_m": round(float(cam_data.clip_start), 4),
        "clip_end_m": round(float(cam_data.clip_end), 2),
        "location_world_m": _round_vec(cam_loc),
        "rotation_euler_deg": _round_vec([math.degrees(a) for a in cam_rot], 2),
        "forward_vector": _round_vec(cam_forward.normalized(), 4),
        "dof": {
            "enabled": bool(cam_data.dof.use_dof),
            "focus_distance_m": round(focus_distance, 3),
            "fstop": round(float(cam_data.dof.aperture_fstop), 2),
            "focus_object": cam_data.dof.focus_object.name if cam_data.dof.focus_object else None,
        },
    }


def _extract_object_blocking(scene, cam_loc: Vector, max_objects: int = 30) -> List[Dict[str, Any]]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    entries: List[Dict[str, Any]] = []

    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue

        eval_obj = obj.evaluated_get(depsgraph)
        world_corners = [eval_obj.matrix_world @ Vector(corner) for corner in eval_obj.bound_box]
        min_v = Vector((min(c.x for c in world_corners), min(c.y for c in world_corners), min(c.z for c in world_corners)))
        max_v = Vector((max(c.x for c in world_corners), max(c.y for c in world_corners), max(c.z for c in world_corners)))
        center = (min_v + max_v) * 0.5
        dims = max_v - min_v
        dist_m = (center - cam_loc).length

        mat_names = [slot.material.name for slot in obj.material_slots if slot.material]
        primary_color = None
        if obj.material_slots and obj.material_slots[0].material:
            mat = obj.material_slots[0].material
            if mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        rgba = node.inputs["Base Color"].default_value
                        primary_color = _round_vec(rgba[:3], 3)
                        break

        entries.append(
            {
                "name": obj.name,
                "collection": obj.users_collection[0].name if obj.users_collection else None,
                "center_world_m": _round_vec(center),
                "dimensions_m": _round_vec(dims),
                "distance_from_camera_m": round(dist_m, 3),
                "depth_band": _classify_distance(dist_m),
                "materials": mat_names[:4],
                "primary_base_color_rgb": primary_color,
            }
        )

    entries.sort(key=lambda item: item["distance_from_camera_m"])
    return entries[:max_objects]


def _extract_lights(scene, cam_loc: Vector) -> List[Dict[str, Any]]:
    lights: List[Dict[str, Any]] = []
    for obj in scene.objects:
        if obj.type != "LIGHT" or obj.hide_render:
            continue
        ldata = obj.data
        loc = obj.matrix_world.translation
        entry: Dict[str, Any] = {
            "name": obj.name,
            "type": ldata.type,
            "energy": round(float(ldata.energy), 2),
            "color_rgb": _round_vec(ldata.color, 3),
            "location_world_m": _round_vec(loc),
            "distance_from_camera_m": round((loc - cam_loc).length, 3),
        }
        if ldata.type == "AREA":
            entry["size_m"] = round(float(ldata.size), 3)
        elif ldata.type == "SPOT":
            entry["spot_size_deg"] = round(math.degrees(float(ldata.spot_size)), 1)
            entry["spot_blend"] = round(float(ldata.spot_blend), 2)
        elif ldata.type == "SUN":
            sun_dir = obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
            entry["direction_vector"] = _round_vec(sun_dir.normalized(), 4)
        lights.append(entry)
    return lights


def _extract_atmosphere_and_passes(scene) -> Dict[str, Any]:
    view_layer = bpy.context.view_layer
    world = scene.world

    mist_info: Dict[str, Any] = {"enabled_pass": bool(getattr(view_layer, "use_pass_mist", False))}
    world_info: Dict[str, Any] = {
        "name": world.name if world else None,
        "has_volume_shader": False,
        "background_color_rgb": None,
        "background_strength": None,
    }

    if world:
        mist_settings = getattr(world, "mist_settings", None)
        if mist_settings:
            mist_info.update(
                {
                    "start_m": round(float(mist_settings.start), 2),
                    "depth_m": round(float(mist_settings.depth), 2),
                    "falloff": mist_settings.falloff,
                }
            )
        if world.use_nodes and world.node_tree:
            for node in world.node_tree.nodes:
                if node.type == "BACKGROUND":
                    world_info["background_color_rgb"] = _round_vec(node.inputs["Color"].default_value[:3], 3)
                    world_info["background_strength"] = round(float(node.inputs["Strength"].default_value), 3)
                elif node.type in {"VOLUME_PRINCIPLED", "VOLUME_SCATTER", "VOLUME_ABSORPTION"}:
                    world_info["has_volume_shader"] = True

    return {
        "z_depth_pass_enabled": bool(getattr(view_layer, "use_pass_z", False)),
        "mist_pass": mist_info,
        "world": world_info,
        "color_management": {
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "exposure": round(float(scene.view_settings.exposure), 2),
        },
        "output_format": scene.render.image_settings.file_format,
    }


def export_blocking_json(scene, output_dir: str, max_objects: int = 30) -> Tuple[Dict[str, Any], Path]:
    """Extract active Blender scene telemetry and save it to JSON."""
    cam_data = _extract_camera_data(scene)
    cam_loc = Vector(cam_data["location_world_m"])
    render = scene.render

    blocking_data: Dict[str, Any] = {
        "metadata": {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "blender_version": bpy.app.version_string,
            "blend_file": os.path.basename(bpy.data.filepath) if bpy.data.filepath else "unsaved_scene.blend",
            "scene_name": scene.name,
            "frame_current": int(scene.frame_current),
            "frame_range": [int(scene.frame_start), int(scene.frame_end)],
            "fps": round(float(render.fps) / max(float(render.fps_base), 0.001), 3),
            "resolution": {
                "x": int(render.resolution_x),
                "y": int(render.resolution_y),
                "percentage": int(render.resolution_percentage),
            },
        },
        "camera": cam_data,
        "atmosphere_and_passes": _extract_atmosphere_and_passes(scene),
        "lights": _extract_lights(scene, cam_loc),
        "blocking_objects": _extract_object_blocking(scene, cam_loc, max_objects=max_objects),
    }

    out_path = Path(bpy.path.abspath(output_dir))
    out_path.mkdir(parents=True, exist_ok=True)
    safe_scene = re.sub(r"[^a-zA-Z0-9_-]+", "_", scene.name).strip("_") or "scene"
    blocking_file = out_path / f"{safe_scene}_f{scene.frame_current:04d}_blocking_data.json"
    blocking_file.write_text(json.dumps(blocking_data, indent=2), encoding="utf-8")
    return blocking_data, blocking_file


# ---------------------------------------------------------------------------
# Blender 5.2 Add-on UI Panel & Operators (English UI)
# ---------------------------------------------------------------------------

if IN_BLENDER:
    class HF_BRIDGE_Settings(bpy.types.PropertyGroup):
        base_url: bpy.props.StringProperty(
            name="LLM Endpoint",
            description="OpenAI-compatible base URL (Ollama or LM Studio MLX)",
            default=DEFAULT_BASE_URL,
        )
        model_name: bpy.props.EnumProperty(
            name="Model",
            description="Local DeepSeek model to use for prompt generation",
            items=AVAILABLE_MODELS,
            default=DEFAULT_MODEL,
        )
        output_dir: bpy.props.StringProperty(
            name="Output Folder",
            description="Directory where blocking and prompt JSON files are saved",
            subtype="DIR_PATH",
            default="//higgsfield_prompts",
        )
        style_brief: bpy.props.StringProperty(
            name="Style Brief",
            description="Optional creative/lookdev direction appended to the scene blocking JSON",
            default="Photorealistic night exterior VFX plate, tactile miniature realism, subtle wet atmosphere.",
        )
        max_objects: bpy.props.IntProperty(
            name="Max Objects",
            description="Maximum number of nearest mesh objects exported",
            default=25,
            min=5,
            max=100,
        )
        temperature: bpy.props.FloatProperty(
            name="Temperature",
            description="Sampling temperature (keep low for consistent JSON and shot continuity)",
            default=0.35,
            min=0.0,
            max=1.5,
        )
        unload_after_run: bpy.props.BoolProperty(
            name="Unload Model After Run",
            description="Free unified RAM after prompt generation before rendering or opening ComfyUI",
            default=False,
        )
        status_message: bpy.props.StringProperty(
            name="Status",
            default="Ready.",
        )

    class HF_BRIDGE_OT_ExportBlockingOnly(bpy.types.Operator):
        bl_idname = "hf_bridge.export_blocking_only"
        bl_label = "Export Blocking JSON"
        bl_description = "Export camera, lighting, object distances, and Depth/Mist metadata only"

        def execute(self, context):
            props = context.scene.hf_bridge_settings
            try:
                _, blocking_file = export_blocking_json(
                    context.scene,
                    props.output_dir,
                    max_objects=props.max_objects,
                )
            except Exception as exc:
                props.status_message = f"Error: {exc}"
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}

            props.status_message = f"Saved: {blocking_file.name}"
            self.report({"INFO"}, f"Exported blocking JSON to {blocking_file}")
            return {"FINISHED"}

    class HF_BRIDGE_OT_GeneratePrompts(bpy.types.Operator):
        bl_idname = "hf_bridge.generate_prompts"
        bl_label = "Generate Higgsfield Prompts"
        bl_description = "Export blocking JSON and call local DeepSeek (Ollama/LM Studio) for English prompts"

        def execute(self, context):
            props = context.scene.hf_bridge_settings
            try:
                blocking_data, blocking_file = export_blocking_json(
                    context.scene,
                    props.output_dir,
                    max_objects=props.max_objects,
                )
                prompt_data = request_higgsfield_prompt(
                    blocking_data=blocking_data,
                    style_brief=props.style_brief,
                    base_url=props.base_url,
                    model=props.model_name,
                    temperature=props.temperature,
                )
                prompt_file = blocking_file.with_name(
                    blocking_file.name.replace("_blocking_data.json", "_higgsfield_prompts.json")
                )
                prompt_file.write_text(json.dumps(prompt_data, indent=2), encoding="utf-8")

                if props.unload_after_run and "11434" in props.base_url:
                    ok, unload_msg = unload_ollama_model(props.model_name, props.base_url)
                    if not ok:
                        self.report({"WARNING"}, unload_msg)

            except urllib.error.URLError as exc:
                msg = f"Connection failed ({props.base_url}): {exc}"
                props.status_message = msg
                self.report({"ERROR"}, msg)
                return {"CANCELLED"}
            except Exception as exc:
                props.status_message = f"Error: {exc}"
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}

            props.status_message = f"Generated: {prompt_file.name}"
            self.report({"INFO"}, f"Saved Higgsfield prompts to {prompt_file}")
            return {"FINISHED"}

    class HF_BRIDGE_OT_UnloadModel(bpy.types.Operator):
        bl_idname = "hf_bridge.unload_model"
        bl_label = "Unload Model (Free RAM)"
        bl_description = "Send keep_alive=0 to Ollama to free M5 Pro unified memory"

        def execute(self, context):
            props = context.scene.hf_bridge_settings
            ok, msg = unload_ollama_model(props.model_name, props.base_url)
            props.status_message = msg
            self.report({"INFO"} if ok else {"WARNING"}, msg)
            return {"FINISHED" if ok else "CANCELLED"}

    class HF_BRIDGE_PT_MainPanel(bpy.types.Panel):
        bl_label = "Higgsfield Prompt Bridge"
        bl_idname = "HF_BRIDGE_PT_main_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Higgsfield"

        def draw(self, context):
            layout = self.layout
            props = context.scene.hf_bridge_settings

            box = layout.box()
            box.label(text="Local LLM (DeepSeek)", icon="CONSOLE")
            box.prop(props, "base_url")
            box.prop(props, "model_name")
            box.prop(props, "temperature")
            box.prop(props, "unload_after_run")

            box = layout.box()
            box.label(text="Export & Brief", icon="CAMERA_DATA")
            box.prop(props, "output_dir")
            box.prop(props, "max_objects")
            box.prop(props, "style_brief")

            col = layout.column(align=True)
            col.scale_y = 1.25
            col.operator("hf_bridge.generate_prompts", icon="SHADERFX")
            col.operator("hf_bridge.export_blocking_only", icon="EXPORT")

            layout.operator("hf_bridge.unload_model", icon="TRASH")

            if props.status_message:
                status_box = layout.box()
                status_box.label(text=props.status_message, icon="INFO")

    CLASSES = (
        HF_BRIDGE_Settings,
        HF_BRIDGE_OT_ExportBlockingOnly,
        HF_BRIDGE_OT_GeneratePrompts,
        HF_BRIDGE_OT_UnloadModel,
        HF_BRIDGE_PT_MainPanel,
    )

    def register():
        for cls in CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.hf_bridge_settings = bpy.props.PointerProperty(type=HF_BRIDGE_Settings)

    def unregister():
        if hasattr(bpy.types.Scene, "hf_bridge_settings"):
            del bpy.types.Scene.hf_bridge_settings
        for cls in reversed(CLASSES):
            bpy.utils.unregister_class(cls)

    if __name__ == "__main__":
        try:
            unregister()
        except Exception:
            pass
        register()
