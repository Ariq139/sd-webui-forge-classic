"""Component policy scoping and replica isolation."""
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from types import SimpleNamespace

from backend.performance.performance_profile import (
    component_scope, configure_performance, feature_value, single_component_execution, suppress_features,
    current_component, execution_component_scope, denoiser_distribution_requested,
)


class ComponentPerformanceTests(unittest.TestCase):
    def make_args(self):
        args = SimpleNamespace(cuda_allocator="native", disable_auto_performance=False,
            experimental_performance=True, cpu=False, deterministic=False,
            multi_gpu_devices=None, parallel_cfg=None, parallel_batch=None,
            text_enc_device="cuda:1", vae_device=None, fp32_unet=False,
            fp32_text_enc=True, fp32_vae=False)
        hw = dict(backend="cuda", capability=(8, 6), vram_bytes=8*1024**3,
                  ram_bytes=32*1024**3, gpu_count=2, stream_supported=True,
                  flash_supported=True, pin_supported=True, cuda_kernels=True, graph_supported=True)
        configure_performance(args, **hw, device_key="cuda:0",
                              additional_devices={"cuda:1": hw})
        return args

    def test_separate_encoder_does_not_disable_local_denoiser(self):
        args = self.make_args()
        self.assertFalse(feature_value(args, "shared_activation_quantization"))
        with component_scope("cuda:0", "denoiser"):
            self.assertTrue(feature_value(args, "shared_activation_quantization"))
            self.assertTrue(single_component_execution(args))
            self.assertFalse(feature_value(args, "pin_shared_memory"))
            with component_scope("cuda:1", "text"):
                self.assertFalse(feature_value(args, "shared_activation_quantization"))
            self.assertTrue(feature_value(args, "shared_activation_quantization"))
        self.assertFalse(feature_value(args, "shared_activation_quantization"))

    def test_experimental_graph_gates_follow_component(self):
        args = self.make_args()
        with component_scope("cuda:0", "denoiser"):
            self.assertTrue(feature_value(args, "experimental_resident_stage_graphs"))
            self.assertTrue(feature_value(args, "experimental_staged_weight_graphs"))
        with component_scope("cuda:1", "text"):
            self.assertFalse(feature_value(args, "experimental_resident_stage_graphs"))
        with component_scope("cuda:0", "denoiser", "replica"):
            self.assertFalse(feature_value(args, "experimental_resident_stage_graphs"))
        args.experimental_performance = False
        configure_performance(args, backend="cuda", capability=(8, 6), vram_bytes=8*1024**3,
                              ram_bytes=32*1024**3, gpu_count=1, graph_supported=True, device_key="cuda:0")
        with component_scope("cuda:0", "denoiser"):
            self.assertFalse(feature_value(args, "experimental_resident_stage_graphs"))
            self.assertFalse(feature_value(args, "experimental_staged_weight_graphs"))

    def test_execution_device_context_unwinds_with_profile(self):
        import torch
        events = []

        @contextmanager
        def device_scope(device):
            events.append(("enter", str(device)))
            try:
                yield
            finally:
                events.append(("exit", str(device)))

        with patch.object(torch.cuda, "device", side_effect=device_scope):
            with self.assertRaisesRegex(RuntimeError, "sample failure"):
                with execution_component_scope("cuda:1", "text"):
                    self.assertEqual(current_component(), ("cuda:1", "text", "single"))
                    raise RuntimeError("sample failure")
        self.assertIsNone(current_component())
        self.assertEqual(events, [("enter", "cuda:1"), ("exit", "cuda:1")])

    def test_auxiliary_placement_is_not_denoiser_distribution(self):
        args = self.make_args()
        self.assertFalse(denoiser_distribution_requested(args))
        args.vae_device = "cuda:1"
        self.assertFalse(denoiser_distribution_requested(args))
        args.parallel_cfg = "auto"
        self.assertTrue(denoiser_distribution_requested(args))

    def test_replica_and_suppression_keep_owner_flags_disabled(self):
        args = self.make_args()
        with component_scope("cuda:0", "denoiser", "replica"):
            self.assertFalse(single_component_execution(args))
            self.assertFalse(feature_value(args, "weight_prefetch_mib", 0))
        with component_scope("cuda:0", "denoiser"), suppress_features(("shared_activation_quantization",)):
            self.assertFalse(feature_value(args, "shared_activation_quantization"))


if __name__ == "__main__":
    unittest.main()
