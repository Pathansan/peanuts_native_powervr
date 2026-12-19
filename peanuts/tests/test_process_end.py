"""The app's own processes end with their work: a game whose screen was closed for good (swiped away in Recents) and the packer once its build is done."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / 'android/app/src/main/java/dev/nxnative/android/GameActivity.java'
PACK = ROOT / 'android/app/src/ondevice/java/dev/nxnative/android/PackService.java'


def body(src, head):
    """The method's text, from its head to its closing brace (four spaces in)."""
    return src[src.index(head):].split('\n    }\n', 1)[0]


class GameScreenGone(unittest.TestCase):
    def setUp(self):
        self.src = GAME.read_text(encoding='utf-8')

    def test_only_for_a_screen_gone_for_good(self):
        # Android recreating the screen (a display move, Don't keep activities) keeps the game
        self.assertIn('if (hostRunning && isFinishing() && !isChangingConfigurations()) endWithoutScreen();', body(self.src, 'protected void onDestroy()'))

    def test_a_new_screen_keeps_its_game(self):
        end = body(self.src, 'private static void endWithoutScreen()')
        self.assertLess(end.index('if (activeInstance != null) return;'), end.index('killProcess'))
        self.assertLess(end.index('ExitWatch.stopped()'), end.index('killProcess'))   # no "the game stopped by itself" notice


class PackerDone(unittest.TestCase):
    def setUp(self):
        self.src = PACK.read_text(encoding='utf-8')

    def test_counts_its_services(self):
        self.assertIn('instances++;', body(self.src, 'public void onCreate()'))
        destroy = body(self.src, 'public void onDestroy()')
        self.assertLess(destroy.index('instances--;'), destroy.index('endIdle();'))

    def test_only_a_done_job_with_nothing_at_work(self):
        end = body(self.src, 'private void endIdle()')
        self.assertIn('if (j == null || !"done".equals(j.state())) return;', end)
        self.assertLess(end.index('if (instances > 0 || shortTool != null || !afterShortTool.isEmpty()) return;'), end.index('killProcess'))


if __name__ == '__main__':
    unittest.main()
