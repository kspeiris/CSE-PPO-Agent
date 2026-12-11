import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class V3UITests(unittest.TestCase):
    def _open_agent(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.sidebar.radio[0].set_value("Portfolio Management").run()
        app.sidebar.radio[1].set_value("AI Rebalancing Agent").run()
        app.selectbox[0].select("V3 learned HOLD / REBALANCE").run()
        self.assertFalse(app.exception)
        app.selectbox[5].select("Saved historical continuation").run()
        self.assertFalse(app.exception)
        return app

    def test_v3_optimizer_hold_path(self):
        app = self._open_agent()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("HOLD" in str(item.value) for item in app.success))
        metrics = {item.label: item.value for item in app.metric}
        self.assertEqual(metrics["One-way turnover"], "0.00%")
        self.assertEqual(metrics["Immediate trade required"], "NO")
        self.assertEqual(metrics["Estimated fee"], "LKR 0.00")
        self.assertTrue(any(item.value == "Allocation comparison" for item in app.subheader))

    def test_v3_optimizer_rebalance_path(self):
        app = self._open_agent()
        app.selectbox[4].select("2023-01-13").run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("REBALANCE" in str(item.value) for item in app.warning))
        metrics = {item.label: item.value for item in app.metric}
        self.assertEqual(metrics["One-way turnover"], "30.00%")
        self.assertEqual(metrics["Immediate trade required"], "YES")
        self.assertEqual(metrics["Estimated fee"], "LKR 226.88")


if __name__ == "__main__":
    unittest.main()

