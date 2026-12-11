"""Optional real Streamlit AppTest smoke test, run after dependencies are installed."""
import unittest
from pathlib import Path
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest=None

@unittest.skipIf(AppTest is None,'Streamlit not installed')
class UITests(unittest.TestCase):
    def test_pages(self):
        app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=40).run()
        self.assertFalse(app.exception)
        # Select the bundled data explicitly if the repository has local outputs.
        app.sidebar.selectbox[0].select('Bundled reference experiment').run()
        self.assertFalse(app.exception)
        for page in ['Performance analytics','Fund allocations','Agent diagnostics','Historical replay','Research & validation','AI Portfolio Optimizer','Overview']:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, f'{page}: {app.exception}')
        app.sidebar.selectbox[1].select('PPO without LSTM').run()
        self.assertFalse(app.exception)
        app.sidebar.selectbox[2].select('73').run()
        self.assertFalse(app.exception)
        app.sidebar.radio[0].set_value('AI Portfolio Optimizer').run()
        self.assertFalse(app.exception)
        app.button[-1].click().run()
        self.assertFalse(app.exception)

if __name__=='__main__': unittest.main()
