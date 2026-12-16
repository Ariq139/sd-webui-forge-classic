"""Mobile Quicksettings layout regression, using stdlib only.

The nested Rows must not inherit a horizontal-sized flex basis from the
vertical Column. These assertions guard the CSS contract even without a live
Gradio browser; visual testing on a phone remains necessary.
"""
from pathlib import Path
import re
import unittest


STYLE = Path(__file__).resolve().parents[1] / "style.css"


def _rule(stylesheet, selector):
    pattern = re.compile(re.escape(selector) + r"\s*\{([^{}]*)\}")
    matches = pattern.findall(stylesheet)
    if len(matches) != 1:
        raise AssertionError(f"Expected one {selector} rule, found {len(matches)}")
    return matches[0]


class MobileQuicksettingsCSS(unittest.TestCase):
    def test_column_children_do_not_have_mobile_vertical_flex_basis(self):
        css = STYLE.read_text(encoding="utf-8")
        self.assertNotRegex(css, r"#quicksettings\s*>\s*\*\s*\{")
        row = _rule(css, "#quicksettings > .quicksettings_row")
        self.assertRegex(row, r"flex:\s*0\s+0\s+auto\s*!important")
        self.assertRegex(row, r"flex-wrap:\s*wrap\s*!important")
        child = _rule(css, "#quicksettings .quicksettings_row > *")
        self.assertRegex(child, r"flex:\s*1\s+1\s+18rem\s*!important")
        self.assertNotRegex(row, r"flex:\s*1\s+1\s+18rem")

    def test_refresh_button_keeps_compact_mobile_width(self):
        css = STYLE.read_text(encoding="utf-8")
        button = _rule(css, "#quicksettings .quicksettings_row > #forge_refresh_checkpoint")
        self.assertRegex(button, r"flex:\s*0\s+0\s+2\.5rem\s*!important")
        self.assertRegex(button, r"min-width:\s*2\.5rem\s*!important")


if __name__ == "__main__":
    unittest.main()
