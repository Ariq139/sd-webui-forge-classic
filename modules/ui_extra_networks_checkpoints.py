import html
import os

from modules import sd_models, shared, ui_extra_networks
from modules.ui_extra_networks_checkpoints_user_metadata import CheckpointUserMetadataEditor


class ExtraNetworksPageCheckpoints(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__("Checkpoints")

        self.allow_prompt = False
        self._forge_native_page = type(self) is ExtraNetworksPageCheckpoints

    def refresh(self):
        shared.refresh_checkpoints()

    def create_item(self, name, index=None, enable_filter=True):
        with sd_models.checkpoints_lock:
            checkpoint = sd_models.checkpoints_list.get(name) or sd_models.checkpoint_aliases.get(name)
        if checkpoint is not None:
            return self._create_item(name, checkpoint, index)

    def _create_item(self, name, checkpoint: sd_models.CheckpointInfo, index):
        path = os.path.splitext(checkpoint.filename)[0]
        search_terms = [self.search_terms_from_path(checkpoint.filename)]
        if checkpoint.sha256:
            search_terms.append(checkpoint.sha256)

        item = {
            "name": checkpoint.name_for_extra,
            "filename": checkpoint.filename,
            "shorthash": checkpoint.shorthash,
            "preview": self.find_preview(path),
            "description": self.find_description(path),
            "search_terms": search_terms,
            "local_preview": f"{path}.{shared.opts.samples_format}",
            "metadata": checkpoint.metadata,
            "sort_keys": {"default": index, **self.get_sort_keys(checkpoint.filename)},
        }
        self.read_user_metadata(item, use_cache=False)
        preferred_modules = item.get("user_metadata", {}).get("vae_te", [])
        item["onclick"] = html.escape(f"return selectCheckpoint({ui_extra_networks.quote_js(name)}, {ui_extra_networks.quote_js(preferred_modules)})")
        return item

    def list_items(self):
        with sd_models.checkpoints_lock:
            checkpoints = list(sd_models.checkpoints_list.items())
        for index, (name, checkpoint) in enumerate(checkpoints):
            yield self._create_item(name, checkpoint, index)

    def allowed_directories_for_previews(self):
        return [v for v in (*shared.cmd_opts.ckpt_dirs, sd_models.model_path) if os.path.isdir(str(v))]

    def create_user_metadata_editor(self, ui, tabname):
        return CheckpointUserMetadataEditor(ui, tabname, self)
