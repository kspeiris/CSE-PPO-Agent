import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class V3UITests(unittest.TestCase):
    def test_v3_optimizer_hold_path(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.sidebar.radio[0].set_value("AI Portfolio Optimizer").run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("V3 learned HOLD / REBALANCE").run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("HOLD" in str(item.value) for item in app.success))


if __name__ == "__main__":
    unittest.main()

