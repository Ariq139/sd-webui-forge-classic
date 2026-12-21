import unittest
from types import SimpleNamespace
from modules.forge_prompt_metadata import (
    conditioning_signature, effective_batch, matching_comments, record_batch,
)


class PromptMetadataTests(unittest.TestCase):
    def test_twelve_slots_keep_resolved_prompt_and_reject_stale_templates(self):
        choices = ["A B D"] * 4 + ["A C D"] * 4 + ["A B D", "A C D"] * 2
        p = SimpleNamespace(all_prompts=choices.copy(), all_negative_prompts=["bad"] * 12,
            _all_prompts_c=["A {B|C} D"] * 12,
            _all_prompts_stripped_c=["A {B|C} D"] * 12)
        keys = []
        saved = []
        for start in (0, 4, 8):
            indices = list(range(start, start + 4))
            batch = p.all_prompts[start:start + 4]
            effective = effective_batch(batch, batch, batch)
            record_batch(p, indices, effective, ["bad"] * 4)
            saved.extend(matching_comments(p, "prompts", indices, effective))
            keys.append(conditioning_signature(effective))
        self.assertEqual(saved, choices)
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(p.all_prompts, choices)
        self.assertEqual(p.main_prompt, choices[0])

    def test_snapshot_is_immutable_and_distinguishes_encoder_geometry(self):
        class Conditioning(list):
            pass
        prompt = Conditioning(["B", "C"])
        prompt.width = 512
        key = conditioning_signature(prompt)
        prompt[0] = "C"
        self.assertNotEqual(key, conditioning_signature(prompt))
        prompt[0] = "B"
        prompt.width = 1024
        self.assertNotEqual(key, conditioning_signature(prompt))
        prompt.width = 512
        self.assertEqual(key, conditioning_signature(prompt))

    def test_comments_and_lora_tags_preserved_only_for_matching_text(self):
        p = SimpleNamespace(all_prompts=["x", "y", "z"], all_negative_prompts=["", "", ""],
            _all_prompts_c=["x # note", "old # note", "z"],
            _all_prompts_stripped_c=["x", "old", "z"])
        values = effective_batch(["x <lora:a:1>", "y"], ["x", "y"], ["x", "new"])
        self.assertEqual(values, ["x <lora:a:1>", "new"])
        self.assertEqual(matching_comments(p, "prompts", [0, 1], ["x", "new"]), ["x # note", "new"])
        record_batch(p, [2, 0], ["z2", "x2"], ["n2", "n0"])
        self.assertEqual(p.all_prompts, ["x2", "y", "z2"])
        self.assertEqual(p.all_negative_prompts, ["n0", "", "n2"])
        self.assertEqual(p.main_prompt, "x2")
        self.assertEqual(matching_comments(p, "prompts", [2], ["z2"]), ["z2"])
        with self.assertRaises(ValueError):
            effective_batch(["x"], ["x"], [])


if __name__ == "__main__":
    unittest.main()
