import unittest
from types import SimpleNamespace
from unittest import mock

from modules.batch_planning import (
    effective_output_batch_index,
    effective_output_batch_size,
    effective_output_generation_index,
    effective_prompt_index,
    group_extra_network_batches,
    restore_grouped_output_order,
    select_batch_values,
)


class ProcessingBatchGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules_forge" / "packages"))

        with mock.patch.object(sys, "argv", ["verify"]):
            from modules import shared, shared_init
            if shared.opts is None:
                shared_init.initialize()
            from modules import processing

        cls.processing = processing

    def test_krea_dynamic_prompts_keep_full_batch_and_original_per_image_text(self):
        from backend.diffusion_engine.krea import Krea2

        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", negative_prompt="", batch_size=4, n_iter=1,
            seed=100, subseed=200,
        )
        p.all_prompts = ["cat", "dog", "car", "tree"]
        p.all_negative_prompts = ["clean", "noisy", "sharp", "blurry"]
        p.all_seeds = [100, 101, 102, 103]
        p.all_subseeds = [200, 201, 202, 203]
        p.disable_extra_networks = True
        original_pairs = list(zip(p.all_prompts, p.all_negative_prompts, p.all_seeds))

        with mock.patch.object(self.processing.shared, "sd_model", object.__new__(Krea2)):
            self.processing._split_batches_for_extra_networks(p)

        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 4)
        self.assertEqual(p.n_iter, 1)
        self.assertEqual(list(zip(p.all_prompts, p.all_negative_prompts, p.all_seeds)), original_pairs)

    def test_krea_different_negative_prompts_do_not_split_batch(self):
        from backend.diffusion_engine.krea import Krea2

        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="fixed", batch_size=4, n_iter=1,
        )
        p.all_prompts = ["same"] * 4
        p.all_negative_prompts = ["x", "y", "x", "z"]
        with mock.patch.object(self.processing.shared, "sd_model", object.__new__(Krea2)):
            self.processing._split_batches_for_extra_networks(p)
        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 4)
        self.assertEqual(p.all_negative_prompts, ["x", "y", "x", "z"])

    def test_other_models_do_not_split_on_dynamic_prompt_text_alone(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", batch_size=3, n_iter=1,
        )
        p.all_prompts = ["a", "b", "c"]
        p.all_negative_prompts = ["", "", ""]
        with mock.patch.object(self.processing.shared, "sd_model", object()):
            self.processing._split_batches_for_extra_networks(p)
        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 3)
        self.assertEqual(p.n_iter, 1)

    def test_mixed_dynamic_lora_tags_cannot_reduce_requested_batch(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", batch_size=4, n_iter=2, seed=100, subseed=200,
        )
        p.all_prompts = [
            "<lora:red:0.8> cat", "<lora:blue:1.0> dog",
            "a car", "<lora:red:0.3> tree",
            "<lora:blue:1.0> lake", "a bird",
            "<lora:green:0.6> path", "<lora:blue:1.0> flower",
        ]
        p.all_negative_prompts = [f"negative {i}" for i in range(8)]
        p.all_seeds = list(range(100, 108))
        p.all_subseeds = list(range(200, 208))
        original = list(zip(p.all_prompts, p.all_negative_prompts, p.all_seeds))

        with self.assertLogs(self.processing.logger, level="WARNING") as logs:
            self.processing._split_batches_for_extra_networks(p)

        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 4)
        self.assertEqual(p.n_iter, 2)
        self.assertEqual(list(zip(p.all_prompts, p.all_negative_prompts, p.all_seeds)), original)
        self.assertIn("first prompt's extra-network selection", logs.output[0])

    def test_dynamic_script_overflow_retains_all_prompts_in_four_image_batches(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", batch_size=4, n_iter=1, seed=100, subseed=200,
        )
        p.all_prompts = [f"dynamic variant {i}" for i in range(8)]
        p.all_negative_prompts = [f"avoid {i}" for i in range(8)]
        p.all_seeds = [100, 101, 102, 103]
        p.all_subseeds = [200, 201, 202, 203]

        self.processing._split_batches_for_extra_networks(p)

        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 4)
        self.assertEqual(p.n_iter, 2)
        self.assertEqual(p._extra_network_original_n_iter, 2)
        self.assertEqual(p.all_seeds, list(range(100, 108)))
        self.assertEqual(p.all_subseeds, list(range(200, 208)))
        for iteration in (0, 1):
            first = iteration * p.batch_size
            last = first + p.batch_size
            self.assertEqual(p.all_prompts[first:last],
                             [f"dynamic variant {i}" for i in range(first, last)])
            self.assertEqual(p.all_negative_prompts[first:last],
                             [f"avoid {i}" for i in range(first, last)])

    def test_krea_reuses_full_batch_for_identical_expanded_prompts(self):
        from backend.diffusion_engine.krea import Krea2

        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", batch_size=4, n_iter=1,
        )
        p.all_prompts = ["same"] * 4
        p.all_negative_prompts = [""] * 4
        with mock.patch.object(self.processing.shared, "sd_model", object.__new__(Krea2)):
            self.processing._split_batches_for_extra_networks(p)
        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 4)

    def test_infinite_dynamic_lora_and_hr_variants_keep_all_four_slots(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", batch_size=4, n_iter=1,
            seed=100, subseed=200, enable_hr=True, infinite_generation=True,
        )
        p.all_prompts = [
            "<lora:alpha:1> cat", "<lora:beta:1> dog",
            "<lora:gamma:1> bird", "<lora:alpha:0.5> fox",
        ]
        p.all_negative_prompts = ["n1", "n2", "n3", "n4"]
        p.all_seeds = [100, 101, 102, 103]
        p.all_subseeds = [200, 201, 202, 203]
        p.all_hr_prompts = ["hr1", "hr2", "hr3", "hr4"]
        p.all_hr_negative_prompts = ["h1", "h2", "h3", "h4"]

        with self.assertLogs(self.processing.logger, level="WARNING"):
            self.processing._split_batches_for_extra_networks(p)

        self.assertIsNone(p._extra_network_batch_plan)
        self.assertEqual(p.batch_size, 4)
        self.assertEqual(p._infinite_pending_groups, [])
        self.assertEqual(len(p.all_prompts), 4)
        self.assertEqual(p.all_seeds, [100, 101, 102, 103])
        self.assertEqual(p.all_hr_prompts, ["hr1", "hr2", "hr3", "hr4"])

    def test_infinite_refresh_reruns_prompt_processing_with_full_batch(self):
        processing = self.processing
        p = processing.StableDiffusionProcessingTxt2Img(
            prompt="template {one|two}",
            negative_prompt="negative",
            batch_size=2,
            n_iter=1,
            seed=100,
            subseed=200,
            infinite_generation=True,
        )
        p._infinite_prompt_template = p.prompt
        p._infinite_negative_prompt_template = p.negative_prompt
        p._infinite_batch_size = 2
        p._infinite_base_seeds = [100, 101]
        p._infinite_base_subseeds = [200, 201]

        seen = []

        def process(processing):
            seen.append((processing.prompt, processing.batch_size, processing.seed))
            processing.all_prompts = [f"choice-{processing.seed + i}" for i in range(processing.batch_size)]
            processing.all_negative_prompts = [processing.negative_prompt] * processing.batch_size

        runner = mock.MagicMock()
        runner.process.side_effect = process
        p.scripts_value = runner

        p.iteration = 1
        processing._refresh_infinite_batch(p)
        first = list(p.all_prompts)
        self.assertEqual(p.batch_size, 2)
        self.assertEqual(p._infinite_pending_groups, [])

        p.iteration = 2
        processing._refresh_infinite_batch(p)
        second = list(p.all_prompts)

        self.assertEqual(seen, [("template {one|two}", 2, 102), ("template {one|two}", 2, 104)])
        self.assertEqual(first, ["choice-102", "choice-103"])
        self.assertEqual(second, ["choice-104", "choice-105"])
        self.assertEqual(p.all_seeds, [104, 105])

    def test_infinite_style_reload_uses_raw_templates_and_new_csv_definitions(self):
        processing = self.processing
        p = processing.StableDiffusionProcessingTxt2Img(
            prompt="raw {cat|dog}", negative_prompt="negative", styles=["art"],
            batch_size=2, n_iter=1, seed=100, subseed=200, infinite_generation=True,
        )
        p._infinite_prompt_template = "raw {cat|dog}"
        p._infinite_negative_prompt_template = "negative"
        p._infinite_batch_size = 2
        p._infinite_base_seeds = [100, 101]
        p._infinite_base_subseeds = [200, 201]
        p._infinite_next_seed_offset = 2

        style = {"positive": "painted", "negative": "clean"}
        calls = []
        class FakeStyles:
            def reload(self):
                calls.append("reload")
            def apply_styles_to_prompt(self, prompt, names):
                self_names = list(names)
                assert self_names == ["art"]
                return f"{prompt}, {style['positive']}"
            def apply_negative_styles_to_prompt(self, prompt, names):
                return f"{prompt}, {style['negative']}"

        def record_cycle(p):
            calls.append((p.prompt, list(p.all_prompts), list(p.all_negative_prompts)))

        runner = mock.MagicMock()
        runner.process.side_effect = record_cycle
        p.scripts_value = runner
        with mock.patch.object(processing.shared, "prompt_styles", FakeStyles()):
            processing._refresh_infinite_batch(p)
            style.update(positive="sketched", negative="soft")
            processing._refresh_infinite_batch(p)

        self.assertEqual(calls, [
            "reload", ("raw {cat|dog}", ["raw {cat|dog}, painted"], ["negative, clean"]),
            "reload", ("raw {cat|dog}", ["raw {cat|dog}, sketched"], ["negative, soft"]),
        ])
        self.assertEqual(p.main_prompt, "raw {cat|dog}, sketched")
        self.assertEqual(p.main_negative_prompt, "negative, soft")
        self.assertEqual(p.all_prompts, ["raw {cat|dog}, sketched"] * 2)

    def test_infinite_style_reload_reapplies_hires_styles_without_duplication(self):
        processing = self.processing
        p = processing.StableDiffusionProcessingTxt2Img(
            prompt="base", negative_prompt="", styles=["art"], batch_size=2, n_iter=1,
            seed=100, subseed=200, enable_hr=True, hr_prompt="hr raw",
            hr_negative_prompt="hr negative", infinite_generation=True,
        )
        p._infinite_prompt_template = "base"
        p._infinite_negative_prompt_template = ""
        p._infinite_hr_prompts_template = ["hr raw"]
        p._infinite_hr_negative_prompts_template = ["hr negative"]
        p._infinite_batch_size = 2
        p._infinite_base_seeds = [100, 101]
        p._infinite_base_subseeds = [200, 201]
        class FakeStyles:
            def reload(self):
                pass
            def apply_styles_to_prompt(self, text, names):
                return text + ", style"
            def apply_negative_styles_to_prompt(self, text, names):
                return text + ", anti-style"

        with mock.patch.object(processing.shared, "prompt_styles", FakeStyles()):
            processing._refresh_infinite_batch(p)
            self.assertEqual(p.all_hr_prompts, ["hr raw, style"] * 2)
            self.assertEqual(p.all_hr_negative_prompts, ["hr negative, anti-style"] * 2)
            processing._refresh_infinite_batch(p)
            self.assertEqual(p.all_hr_prompts, ["hr raw, style"] * 2)
            self.assertEqual(p.all_hr_negative_prompts, ["hr negative, anti-style"] * 2)

    def test_infinite_static_seed_offsets_do_not_overlap(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="static", negative_prompt="", batch_size=3, n_iter=1,
            seed=100, subseed=200, infinite_generation=True,
        )
        p._infinite_prompt_template = p.prompt
        p._infinite_negative_prompt_template = p.negative_prompt
        p._infinite_batch_size = 3
        p._infinite_base_seeds = [100, 101, 102]
        p._infinite_base_subseeds = [200, 201, 202]
        p._infinite_next_seed_offset = 3
        with mock.patch.object(self.processing, "_extra_network_signature", return_value=()):
            for offset in (3, 6, 9):
                self.processing._refresh_infinite_batch(p)
                self.assertEqual(p.all_seeds, list(range(100 + offset, 103 + offset)))
                self.assertEqual(p.all_subseeds, list(range(200 + offset, 203 + offset)))
                self.assertEqual(len(p.all_prompts), 3)
                self.assertEqual(p._infinite_next_seed_offset, offset + 3)

    def test_infinite_hr_refresh_preserves_all_distinct_prompts_in_one_batch(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", negative_prompt="", batch_size=3, n_iter=1, enable_hr=True,
            hr_prompt="hr", hr_negative_prompt="hr neg", seed=100, subseed=200, infinite_generation=True,
        )
        p._infinite_batch_size = 3
        p._infinite_base_seeds = [100, 101, 102]
        p._infinite_base_subseeds = [200, 201, 202]
        p._infinite_hr_prompts_template = ["hr A", "hr B", "hr C"]
        p._infinite_hr_negative_prompts_template = ["hr neg"] * 3
        p.all_hr_prompts = ["previous group"]
        p.all_hr_negative_prompts = ["previous group"]
        runner = mock.MagicMock()

        def expand(processing):
            processing.all_prompts = ["lora A", "lora B", "lora C"]

        runner.process.side_effect = expand
        p.scripts_value = runner

        self.processing._refresh_infinite_batch(p)
        self.assertEqual(p.batch_size, 3)
        self.assertEqual(p.all_prompts, ["lora A", "lora B", "lora C"])
        self.assertEqual(p.all_hr_prompts, ["hr A", "hr B", "hr C"])
        self.assertEqual(p._infinite_pending_groups, [])
        self.processing._refresh_infinite_batch(p)
        self.assertEqual(p.all_hr_prompts, ["hr A", "hr B", "hr C"])

    def test_aligned_signatures_keep_requested_batches(self):
        signatures = ["a", "a", "b", "b"]

        self.assertIsNone(group_extra_network_batches(signatures, batch_size=2))

    def test_infinite_overflow_uses_full_width_contiguous_batches_not_prompt_groups(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="test", batch_size=2, n_iter=1, seed=10, subseed=20, infinite_generation=True,
        )
        p.all_prompts = ["a0", "a1", "a2", "b3", "a4"]
        p.all_negative_prompts = [f"n{i}" for i in range(5)]
        p.all_seeds = list(range(10, 15))
        p.all_subseeds = list(range(20, 25))
        self.processing._split_batches_for_extra_networks(p)
        groups = []
        while True:
            groups.append((list(p.all_prompts), list(p.all_seeds), list(p.all_negative_prompts)))
            if not p._infinite_pending_groups:
                break
            self.processing._take_infinite_group(p)
        self.assertEqual(groups, [
            (["a0", "a1"], [10, 11], ["n0", "n1"]),
            (["a2", "b3"], [12, 13], ["n2", "n3"]),
            (["a4"], [14], ["n4"]),
        ])

    def test_infinite_refresh_advances_seeds_by_expanded_count(self):
        p = self.processing.StableDiffusionProcessingTxt2Img(
            prompt="template", negative_prompt="", batch_size=2, n_iter=1,
            seed=100, subseed=200, infinite_generation=True,
        )
        p._infinite_prompt_template = p.prompt
        p._infinite_negative_prompt_template = ""
        p._infinite_batch_size = 2
        p._infinite_base_seeds = [100, 101]
        p._infinite_base_subseeds = [200, 201]
        p._infinite_next_seed_offset = 2
        seen = []
        def expand(processing):
            seen.append(processing.seed)
            processing.all_prompts = [f"a{i}" for i in range(4)]
            processing.all_negative_prompts = [""] * 4
            processing.all_seeds = list(range(processing.seed, processing.seed + 4))
            processing.all_subseeds = list(range(processing.subseed, processing.subseed + 4))
        p.scripts_value = mock.MagicMock()
        p.scripts.process.side_effect = expand
        with mock.patch.object(self.processing, "_extra_network_signature", return_value="a"):
            self.processing._refresh_infinite_batch(p)
            self.assertEqual(p.all_seeds, [102, 103])
            self.processing._take_infinite_group(p)
            self.assertEqual(p.all_seeds, [104, 105])
            self.processing._refresh_infinite_batch(p)
        self.assertEqual(seen, [102, 106])

    def test_mixed_signatures_are_grouped_in_first_seen_order(self):
        signatures = ["a", "b", "a", "b", "a"]

        plan = group_extra_network_batches(signatures, batch_size=2)

        self.assertEqual(plan, [[0, 2], [4], [1, 3]])
        self.assertTrue(all(len({signatures[index] for index in batch}) == 1 for batch in plan))

    def test_output_bundles_and_infotexts_restore_original_order(self):
        images = ["image-0", "mask-0", "image-2", "image-1"]
        image_records = [
            (0, 0, 0, 2),
            (2, 1, 2, 3),
            (1, 2, 3, 4),
        ]
        infotext_records = [
            (0, 0, "info-0"),
            (2, 1, "info-2"),
            (1, 2, "info-1"),
        ]

        ordered_images, ordered_infotexts = restore_grouped_output_order(images, image_records, infotext_records)

        self.assertEqual(ordered_images, ["image-0", "mask-0", "image-1", "image-2"])
        self.assertEqual(ordered_infotexts, ["info-0", "info-1", "info-2"])

    def test_grouped_batch_values_follow_original_indices(self):
        values = [10, 11, 12, 13]

        selected = select_batch_values(values, iteration=1, batch_size=2, batch_indices=[0, 2])

        self.assertEqual(selected, [10, 12])

    def test_grouped_filename_values_follow_original_batch(self):
        processing = SimpleNamespace(
            _current_output_index=3,
            _extra_network_original_batch_size=2,
            all_seeds=[10, 11, 12, 13],
            batch_index=0,
            batch_size=1,
            iteration=3,
            n_iter=4,
        )
        self.assertEqual(effective_output_batch_size(processing), 2)
        self.assertEqual(effective_output_batch_index(processing), 1)
        self.assertEqual(effective_output_generation_index(processing), 3)

    def test_grouped_prompt_metadata_uses_original_index(self):
        all_prompts = ["zero", "one", "two", "three"]
        processing = SimpleNamespace(
            all_prompts=all_prompts,
            _current_batch_indices=[1, 3],
        )

        self.assertEqual(effective_prompt_index(processing, 1, ["one", "three"]), 3)
        self.assertEqual(effective_prompt_index(processing, 1, all_prompts), 1)


if __name__ == "__main__":
    unittest.main()
