import os
import tempfile
from collections import namedtuple
from pathlib import Path

import gradio as gr
import gradio.processing_utils
import gradio.utils
from PIL import Image, PngImagePlugin

from modules import shared

Savedfile = namedtuple("Savedfile", ["name"])


def register_tmp_file(gradio_app: gr.Blocks, filename: os.PathLike):
    filename = gradio.utils.abspath(filename)
    gradio_app.temp_file_sets[0] = gradio_app.temp_file_sets[0] | {filename}


def check_tmp_file(gradio_app: gr.Blocks, filename: os.PathLike) -> bool:
    filename = gradio.utils.abspath(filename)
    return any(filename in fileset for fileset in gradio_app.temp_file_sets)


def save_pil_to_file(pil_image: Image.Image, cache_dir: os.PathLike = None, name: str = "image", format: str = "webp"):
    """Save an image using Gradio 5's cache API while preserving PNG metadata."""

    already_saved_as = getattr(pil_image, "already_saved_as", None)
    if already_saved_as and os.path.isfile(already_saved_as):
        register_tmp_file(shared.demo, already_saved_as)
        filename_with_mtime = f"{already_saved_as}?{os.path.getmtime(already_saved_as)}"
        register_tmp_file(shared.demo, filename_with_mtime)
        return filename_with_mtime

    if shared.opts.temp_dir:
        dir = shared.opts.temp_dir
    else:
        dir = cache_dir or tempfile.gettempdir()
    os.makedirs(dir, exist_ok=True)

    use_metadata = False
    metadata = PngImagePlugin.PngInfo()
    for key, value in pil_image.info.items():
        if isinstance(key, str) and isinstance(value, str):
            metadata.add_text(key, value)
            use_metadata = True

    file_obj = tempfile.NamedTemporaryFile(delete=False, suffix=".png", dir=dir)
    try:
        pil_image.save(file_obj, format="PNG", pnginfo=(metadata if use_metadata else None))
    finally:
        file_obj.close()

    return file_obj.name


async def async_move_files_to_cache(data, block, postprocess=False, check_in_upload_folder=False, keep_in_cache=False):
    """
    Move any files in `data` to cache and (optionally), adds URL prefixes (/file=...) needed to access the cached file.
    Also handles the case where the file is on an external Gradio app (/proxy=...).

    Runs after .postprocess() and before .preprocess().

    Copied from gradio's processing_utils.py

    Args:
        data: The input or output data for a component. Can be a dictionary or a dataclass
        block: The component whose data is being processed
        postprocess: Whether its running from postprocessing
        check_in_upload_folder: If True, instead of moving the file to cache, checks if the file is in already in cache (exception if not).
        keep_in_cache: If True, the file will not be deleted from cache when the server is shut down.
    """

    from gradio import FileData
    from gradio.data_classes import GradioModel, GradioRootModel
    from gradio.utils import get_upload_folder, is_in_or_equal, is_static_file
    from gradio_client import utils as client_utils

    api_prefix = getattr(gradio.processing_utils, "API_PREFIX", "")
    is_file_obj = getattr(client_utils, "is_file_obj_with_meta", client_utils.is_file_obj)

    async def _move_to_cache(d: dict):
        payload = FileData(**d)
        raw_path = payload.path
        payload.path = raw_path.rsplit("?", 1)[0]
        # The saved filename's mtime is a browser cache-buster, not part
        # of the filesystem path. Preserve it only for files we explicitly
        # registered, never for client-supplied or arbitrary query strings.
        version = raw_path[len(payload.path) + 1:] if raw_path != payload.path else ""
        cache_buster = ("?" + version if version and version.replace(".", "", 1).isdigit()
                        and check_tmp_file(shared.demo, payload.path) else "")

        if payload.url and postprocess and client_utils.is_http_url_like(payload.url):
            payload.path = payload.url
        elif is_static_file(payload):
            pass
        elif not block.proxy_url:
            if check_tmp_file(shared.demo, payload.path):
                temp_file_path = payload.path
            else:
                # Respect Gradio's blocked/allowed-path security contract for
                # paths not explicitly registered by this server instance.
                if not client_utils.is_http_url_like(payload.path):
                    gradio.processing_utils._check_allowed(payload.path, check_in_upload_folder)
                if check_in_upload_folder and not client_utils.is_http_url_like(payload.path):
                    path = os.path.abspath(payload.path)
                    if not is_in_or_equal(path, get_upload_folder()):
                        raise ValueError(f"File {path} is not in the upload folder and cannot be accessed.")
                if not payload.is_stream:
                    temp_file_path = await block.async_move_resource_to_block_cache(payload.path)
                    if temp_file_path is None:
                        raise ValueError("Did not determine a file path for the resource.")
                    payload.path = temp_file_path
                    if keep_in_cache:
                        block.keep_in_cache.add(payload.path)

        url_prefix = f"{api_prefix}/stream/" if payload.is_stream else f"{api_prefix}/file="
        if block.proxy_url:
            proxy_url = block.proxy_url.rstrip("/")
            proxy_prefix = f"{api_prefix}/proxy={proxy_url}" if api_prefix else f"/proxy={proxy_url}"
            url = f"{proxy_prefix}{url_prefix}{payload.path}"
        elif client_utils.is_http_url_like(payload.path) or payload.path.startswith(f"{url_prefix}") or payload.path.startswith("/file=") or payload.path.startswith("/stream/"):
            url = payload.path
        else:
            url = f"{url_prefix}{payload.path}"
        payload.url = url + cache_buster if not client_utils.is_http_url_like(url) else url

        return payload.model_dump()

    if isinstance(data, (GradioRootModel, GradioModel)):
        data = data.model_dump()

    return await client_utils.async_traverse(data, _move_to_cache, is_file_obj)


def install_ui_tempdir_override():
    """
    override save to file function so that it also writes PNG info.
    override Gradio's move_files_to_cache function to prevent it from writing a copy into a temporary directory.
    """

    gradio.processing_utils.save_pil_to_cache = save_pil_to_file
    gradio.processing_utils.async_move_files_to_cache = async_move_files_to_cache


def on_tmpdir_changed():
    if shared.opts.temp_dir == "" or shared.demo is None:
        return

    os.makedirs(shared.opts.temp_dir, exist_ok=True)

    register_tmp_file(shared.demo, os.path.join(shared.opts.temp_dir, "x"))


def cleanup_tmpdr():
    temp_dir = shared.opts.temp_dir
    if temp_dir == "" or not os.path.isdir(temp_dir):
        return

    for root, _, files in os.walk(temp_dir, topdown=False):
        for name in files:
            _, extension = os.path.splitext(name)
            if extension != ".png":
                continue

            filename = os.path.join(root, name)
            os.remove(filename)


def is_gradio_temp_path(path: str) -> bool:
    """Check if the path is a temp dir used by gradio"""
    path = Path(path)
    if shared.opts.temp_dir and path.is_relative_to(shared.opts.temp_dir):
        return True
    if gradio_temp_dir := os.environ.get("GRADIO_TEMP_DIR"):
        if path.is_relative_to(gradio_temp_dir):
            return True
    if path.is_relative_to(Path(tempfile.gettempdir()) / "gradio"):
        return True
    return False
