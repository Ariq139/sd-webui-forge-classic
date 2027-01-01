"""CPU regression contracts for video budgeting, causal input and export."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from backend.memory.pressure import video_budget as budget
from backend.model_specific.wan.video_memory import EndpointClip
from modules.video.video_stream import encode_frames
from modules_forge.native.native_video_memory import checkpoint_estimates, ltx_workspace
from modules_forge.native.native_video_export import rgb_frames


class VideoMemoryTests(unittest.TestCase):
    def test_temporal_workspace_scales_with_frames(self):
        self.assertEqual(budget.latent_extent(81, 4), 21)
        self.assertEqual(budget.latent_extent(121, 8), 16)
        a = budget.transformer_workspace((1, 16, 21, 64, 96), (1, 2, 2), 1536, 8960, 2)
        b = budget.transformer_workspace((1, 16, 41, 64, 96), (1, 2, 2), 1536, 8960, 2, extra_channels=20)
        self.assertGreater(b, a)
        self.assertGreater(ltx_workspace(768, 512, 241, 2, {"hidden_size": 4096}),
                           ltx_workspace(768, 512, 121, 2, {"hidden_size": 4096}))

    def test_host_admission_distinguishes_cache(self):
        with patch.object(budget, "available_host_bytes", return_value=(2*budget.GIB, 16*budget.GIB)):
            self.assertTrue(budget.host_room(512*budget.MIB))
            self.assertFalse(budget.host_room(0, optional=True))
            with self.assertRaises(MemoryError):
                budget.require_host_room(2*budget.GIB, "test")

    def test_offload_recovery_and_ownership(self):
        values = dict(available=16*budget.GIB, total=24*budget.GIB,
                      largest_component=8*budget.GIB, workspace=2*budget.GIB)
        self.assertEqual(budget.offload_plan("automatic", **values), "model")
        values["available"] = 4*budget.GIB
        self.assertEqual(budget.offload_plan("automatic", **values), "group")
        self.assertEqual(budget.offload_plan("automatic", host_pressure=2, **values), "sequential")
        self.assertEqual(budget.offload_plan("none", **values), "none")
        self.assertEqual(budget.offload_plan("automatic", retry=True, **values), "sequential")
        self.assertEqual(budget.offload_plan("none", retry=True, quantized=True, **values), "model")
        self.assertEqual(budget.offload_plan("automatic", retry=True, two_stage=True, **values), "model")

    def test_sparse_endpoints_match_dense_clip_and_mask(self):
        for first, last in ((torch.rand(1, 4, 8, 3), None),
                            (None, torch.rand(1, 4, 8, 3)),
                            (torch.rand(1, 4, 8, 3), torch.rand(1, 4, 8, 3))):
            clip = EndpointClip(13, 4, 8, first, last)
            dense = torch.full((13, 4, 8, 3), .5)
            mask = torch.ones(1, 1, 16, 2, 3)
            if first is not None:
                dense[:len(first)] = first
                mask[:, :, :len(first)+3] = 0
            if last is not None:
                dense[-len(last):] = last
                mask[:, :, -len(last):] = 0
            pieces = [clip.read(0, 1)] + [clip.read(i, i+2) for i in range(1, 13, 2)]
            self.assertTrue(torch.equal(torch.cat(pieces), dense))
            original = 1 - mask.view(1, 4, 4, 2, 3).transpose(1, 2)
            self.assertTrue(torch.equal(clip.mask(4).expand_as(original), original))

    def test_local_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "transformer"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"hidden_size": 64, "quantization_config": {"quant_method": "bitsandbytes"}}))
            (model / "weights.safetensors").write_bytes(b"0" * 64)
            size, quantized, config = checkpoint_estimates(directory, 2)
            self.assertEqual(size, 128)
            self.assertTrue(quantized)
            self.assertEqual(config["hidden_size"], 64)

    def test_rgb_conversion_is_incremental_and_nonmutating(self):
        video = np.linspace(0, 1, 3*4*8*3, dtype=np.float32).reshape(3, 4, 8, 3)
        original = video.copy()
        actual = list(rgb_frames(video, lambda: None))
        np.testing.assert_array_equal(np.stack(actual), (original*255).astype(np.uint8))
        np.testing.assert_array_equal(video, original)

    def test_interrupted_export_never_publishes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "movie.mp4"
            output.write_bytes(b"old")
            command = [sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())"]
            frame = np.zeros((2, 2, 3), dtype=np.uint8)
            def cancel():
                raise InterruptedError()
            with self.assertRaises(InterruptedError):
                encode_frames(command, str(output), frame.shape, iter((frame,)), before_publish=cancel)
            self.assertEqual(output.read_bytes(), b"old")
            self.assertEqual(list(Path(directory).iterdir()), [output])
            encode_frames(command, str(output), frame.shape, iter((frame, frame)))
            self.assertEqual(output.stat().st_size, 2*frame.nbytes)


if __name__ == "__main__":
    unittest.main()
