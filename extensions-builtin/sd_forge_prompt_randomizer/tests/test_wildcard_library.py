"""Regression tests for local wildcard creation/removal and existing editing."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_prompt_randomizer import Expander
from forge_wildcard_library import ExpansionError, MAX_FILE_BYTES, WildcardLibrary


class WildcardLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "wildcards"
        self.library = WildcardLibrary(self.root)

    def test_create_nested_load_expand_remove(self):
        name, text, revision = self.library.create("clothes/colors", "# comment\r\nred\r\n")
        self.assertEqual(name, "clothes/colors.txt")
        self.assertEqual(text, "# comment\nred\n")
        self.assertEqual(self.library.names(), [name])
        self.assertEqual(self.library.read(name), (text, revision))
        expander = Expander(self.root)
        self.assertEqual(expander.expand("__clothes/colors__", 0), "red")
        self.library.remove(name, revision)
        self.assertEqual(self.library.names(), [])
        self.assertTrue((self.root / "clothes").is_dir())
        # A previously read file remains in the request-local snapshot.
        self.assertEqual(expander.expand("__clothes/colors__", 0), "red")
        with self.assertRaises(ExpansionError):
            Expander(self.root).expand("__clothes/colors__", 0)

    def test_no_overwrite_and_revision_guard(self):
        name, _, revision = self.library.create("colors.txt", "red")
        with self.assertRaises(ExpansionError):
            self.library.create("colors", "blue")
        self.assertEqual(self.library.read(name)[0], "red")
        new_revision, changed = self.library.save(name, "green", revision)
        self.assertTrue(changed)
        with self.assertRaises(ExpansionError):
            self.library.remove(name, revision)
        self.assertEqual(self.library.read(name)[0], "green")
        self.library.remove(name, new_revision)
        self.assertFalse((self.root / name).exists())

    def test_invalid_names_and_entries(self):
        for name in ("../escape", "/absolute", "C:/escape", "a//b",
                     "a/../b", "a/__b", "NUL.txt", "foo./bar", ".txt", "a"*201):
            with self.subTest(name=name), self.assertRaises(ExpansionError):
                self.library.create(name, "red")
        for text in ("", "# comments only", "a\0b", "é" * MAX_FILE_BYTES):
            with self.assertRaises(ExpansionError):
                self.library.create("invalid", text)
        self.assertFalse(self.root.exists())

    def test_symlink_escape(self):
        outside = Path(self.temp.name) / "outside"
        outside.mkdir()
        target = outside / "keep.txt"
        target.write_text("keep", encoding="utf-8")
        self.root.mkdir()
        try:
            (self.root / "link").symlink_to(outside, target_is_directory=True)
            (self.root / "alias.txt").symlink_to(target)
            (self.root / "dangling.txt").symlink_to(outside / "missing.txt")
        except (NotImplementedError, OSError):
            self.skipTest("Symlinks unavailable")
        with self.assertRaises(ExpansionError):
            self.library.create("link/new", "red")
        with self.assertRaises(ExpansionError):
            self.library.create("dangling", "red")
        with self.assertRaises(ExpansionError):
            self.library.remove("alias.txt", "revision")
        self.assertEqual(target.read_text(encoding="utf-8"), "keep")
        self.assertFalse((outside / "new.txt").exists())


if __name__ == "__main__":
    unittest.main()
