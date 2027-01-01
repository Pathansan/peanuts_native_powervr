"""A phone on which the host gets no Vulkan device (its loader or GPU driver is older than Vulkan 1.3, or lacks timeline semaphores, dynamic rendering or a graphics and
compute queue: engine/gfx/vk_android/vka_dev.c init_once). The game runs on without a picture (#3203, #486).

The replay: the format queries answer "nothing" without a device. With an instance older than 1.3 the function they ask is not even loaded, and the present of the first
frame called it through a null pointer. vka_tex_fmt.c's and vka_tex_desc.c's own code is built with a stand-in driver, one process per case.
The start-up notice: it says for certain that nothing is drawn, and only then; whatever else is missing keeps the words it had. GameActivity.readinessDecide's own lines are
compiled into a stand-in activity, with the launcher's Readiness, MaliDriver and DriverMatch."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VKA = ROOT / 'engine/gfx/vk_android'
APP = ROOT / 'app/src/main/java/dev/peanuts'
FACTS = ROOT / 'app/src/jvmtest/honor-pnm-n49.readiness.txt'   # a phone that has everything


def between(path, start, end):
    s = path.read_text(encoding='utf-8')
    a = s.index(start)
    return s[a:s.index(end, a)]


C_HEAD = r'''
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan_core.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
int nvn_fmt_bpb(int fmt, int *bw, int *bh);
#define VRED(...) (fprintf(stderr, "[RED] vk: " __VA_ARGS__), fputc('\n', stderr))
#define VLOG(...) ((void)0)
static inline int vkrb_fallback(int have, int alt) { return !have && alt; }
struct { VkPhysicalDevice pd; VkDevice dev; } V;   // (not static: the compiler would take the one function ever stored in vk for its only value)
struct { PFN_vkGetPhysicalDeviceFormatProperties vkGetPhysicalDeviceFormatProperties; } vk;
VkFormatFeatureFlags feats(VkFormat f);
'''

C_MAIN = r'''
static int asked; static VkFormatFeatureFlags has;
static void answer(VkPhysicalDevice pd, VkFormat f, VkFormatProperties *p) { (void)pd; (void)f; asked++; *p = (VkFormatProperties){0, has, has}; }
enum { RGBA8 = 0x25 };
#define EXPECT(e) do { if (!(e)) { fprintf(stderr, "line %d: %s\n", __LINE__, #e); return 2; } } while (0)
int main(int argc, char **argv) {
    const char *c = argc > 1 ? argv[1] : ""; static int obj; vka_fmt f = {0};
    has = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
    if (strcmp(c, "old_loader")) { vk.vkGetPhysicalDeviceFormatProperties = answer; V.pd = (VkPhysicalDevice)&obj; }   // else: vka_init stopped before the instance (#3203)
    if (!strcmp(c, "old_loader") || !strcmp(c, "old_driver")) {   // old_driver: it stopped at the driver's version (#486)
        EXPECT(!vka_fmt_of(RGBA8, &f)); EXPECT(!vka_fmt_of(600, &f)); EXPECT(!feats(VK_FORMAT_R8G8B8A8_UNORM)); EXPECT(!buf_feats(VK_FORMAT_R8G8B8A8_UNORM)); EXPECT(!asked);
        return 0;
    }
    if (!strcmp(c, "device")) {   // an answer from before the device is not kept, one from the device is
        EXPECT(!vka_fmt_of(RGBA8, &f) && !feats(VK_FORMAT_R8G8B8A8_UNORM) && !buf_feats(VK_FORMAT_R8G8B8A8_UNORM));
        V.dev = (VkDevice)&obj;
        EXPECT(vka_fmt_of(RGBA8, &f) && f.vk == VK_FORMAT_R8G8B8A8_UNORM && f.bpb == 4 && asked == 1);
        EXPECT(vka_fmt_of(RGBA8, &f) && feats(VK_FORMAT_R8G8B8A8_UNORM) == has && asked == 1);
        EXPECT(buf_feats(VK_FORMAT_R8G8B8A8_UNORM) == has && buf_feats(VK_FORMAT_R8G8B8A8_UNORM) == has && asked == 2);
        return 0;
    }
    has = 0; V.dev = (VkDevice)&obj;   // "lacks": a device without the format
    EXPECT(!vka_fmt_of(RGBA8, &f) && !vka_fmt_of(RGBA8, &f) && asked == 1);
    return 0;
}
'''


@unittest.skipUnless(shutil.which('cc'), 'needs a C compiler')
class FormatQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='peanuts-nodev-')
        cls.addClassCleanup(cls.tmp.cleanup)
        d = Path(cls.tmp.name)
        fmt = re.search(r'typedef struct \{[^}]*\} vka_fmt;', (VKA / 'vka.h').read_text(encoding='utf-8'))
        assert fmt is not None
        (d / 't.c').write_text('\n'.join([
            C_HEAD, fmt.group(0), between(VKA / 'vka_tex_int.h', 'static VkFormat srgb_twin(', '\n}\n') + '\n}\n',
            between(VKA / 'vka_tex_fmt.c', '// ---------- Formats ----------', '// Textures of one memory and shape share an image'),
            between(VKA / 'vka_tex_desc.c', 'static VkFormatFeatureFlags buf_feats(', '\n}\n') + '\n}\n', C_MAIN]), encoding='utf-8')
        cls.bin = d / 't'
        subprocess.run(['cc', '-std=gnu11', '-O1', '-Wall', '-Wno-unused-function', '-I', str(ROOT / 'third_party/vulkan-headers/include'), '-I', str(ROOT / 'engine/gfx/nvn/include'),
                        '-o', str(cls.bin), str(d / 't.c'), str(ROOT / 'engine/gfx/nvn/nvn_tex.c'), '-lpthread'], check=True)

    def run_case(self, case):
        r = subprocess.run([str(self.bin), case], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f'{case}: {r.stderr}')
        return r.stderr

    def test_no_instance_functions(self):
        self.assertEqual(self.run_case('old_loader'), '', 'no line about a device that is not there')

    def test_no_device(self):
        self.assertEqual(self.run_case('old_driver'), '')

    def test_with_a_device(self):
        self.assertEqual(self.run_case('device'), '')
        self.assertEqual(self.run_case('lacks').count('has no Vulkan format on this device'), 1)


# readinessDecide's lines from its "placed" to the dialog, in an activity that keeps what the dialog was given
JAVA = r'''
package dev.peanuts.app;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

final class Notice {
    static final class Build { static final class VERSION { static int SDK_INT; } }
    static final class Pack { static boolean guest; static boolean guestVulkan(String id) { return guest; } }
    static final class GpuDriver {
        static final class Info { final String name; Info(String name) { this.name = name; } String label() { return name; } }
        static Info selected(Object c, String id) { return pick; }
        static Info pick;
    }
    static String details(List<Readiness.Check> fails, List<Readiness.Check> warns, String gpu) { return ""; }
    void readinessDialog(String title, String msg, String details, String report, String go, boolean required) { System.out.println(go + "\t" + msg.replace("\n", " ")); }
    @ANDROID12@
    void decide(String id, Map<String, String> f, boolean ownPick) {
        GpuDriver.Info picked = GpuDriver.pick;
        List<Readiness.Check> l = Readiness.evaluate(f, Readiness.parseReqs("required|ram_gib|10|Memory: a lot"));
        List<Readiness.Check> fails = Readiness.of(l, Readiness.Status.FAIL), warns = Readiness.of(l, Readiness.Status.WARNING);
        String gpu = "", report = "";
        StringBuilder m = new StringBuilder("Missing: ");
        for (Readiness.Check c : fails) m.append(c.title).append(", ");
        m.setLength(m.length() - 2);
        @NOTICE@
    }
    /** Of each case: Android's SDK, the memory in GiB, the picked driver ("-": System), "own" or "line" (a user's line picks the driver), "guest" or "nvn", the facts' file */
    public static void main(String[] a) throws Exception {
        for (int i = 0; i + 5 < a.length; i += 6) {
            Build.VERSION.SDK_INT = Integer.parseInt(a[i]);
            GpuDriver.pick = a[i + 2].equals("-") ? null : new GpuDriver.Info(a[i + 2]);
            Pack.guest = a[i + 4].equals("guest");
            new Notice().decide("0123456789ABCDEF", Readiness.merge(Files.readString(Path.of(a[i + 5])), Double.parseDouble(a[i + 1]), Build.VERSION.SDK_INT), a[i + 3].equals("own") && GpuDriver.pick != null);
        }
    }
}
'''
BLACK, TRY = 'Start anyway (black screen)', 'Try anyway'
MAY = 'The game may stop or draw wrongly.'
NO_DEVICE = {'vk.instance': '1.1.0', 'vk.api': '1.1.295', 'queue.graphicsCompute': '0', 'feature.timelineSemaphore': '0', 'feature.dynamicRendering': '0'}
PLACED = ('ext.VK_KHR_map_memory2', 'ext.VK_EXT_map_memory_placed', 'feature.memoryMapPlaced')


@unittest.skipUnless(shutil.which('javac') and shutil.which('java'), 'no JDK')
class StartUpNotice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='peanuts-notice-')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dir = Path(cls.tmp.name)
        activity = APP / 'app/GameActivity.java'
        lines = between(activity, '// Without placed memory maps the GPU sees none', '\n        } else {')
        android12 = between(activity, 'static String android12Note(', '\n    }\n') + '\n    }\n'
        src = cls.dir / 'Notice.java'
        src.write_text(JAVA.replace('@ANDROID12@', android12).replace('@NOTICE@', lines), encoding='utf-8')
        subprocess.run(['javac', '-encoding', 'UTF-8', '-d', str(cls.dir), str(src), str(APP / 'app/Readiness.java'), str(APP / 'online/OnlineEnv.java'),
                        str(APP / 'ui/MaliDriver.java'), str(APP / 'ui/DriverMatch.java')], check=True)
        cls.facts = dict(l.split('=', 1) for l in FACTS.read_text(encoding='utf-8').splitlines() if '=' in l)
        cls.host = re.findall(r'new Req\(true, "([^"]+)"', (APP / 'app/Readiness.java').read_text(encoding='utf-8'))

    def notice(self, facts=None, *, only=None, sdk=36, ram=15, picked='-', by='own', kind='nvn'):
        """The button and the text for this phone with some facts changed (None: not reported), or with only these"""
        have = dict(only) if only is not None else {**self.facts, **(facts or {})}
        p = self.dir / 'facts.txt'
        p.write_text(''.join(f'{k}={v}\n' for k, v in have.items() if v is not None), encoding='utf-8')
        r = subprocess.run(['java', '-Dstdout.encoding=UTF-8', '-Dfile.encoding=UTF-8', '-cp', str(self.dir), 'dev.peanuts.app.Notice', str(sdk), str(ram), picked, by, kind, str(p)],
                           capture_output=True, encoding='utf-8')
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.rstrip('\n').split('\t')

    def test_no_device_is_certain(self):
        for fact, value in NO_DEVICE.items():
            with self.subTest(fact):
                self.assertIn(fact, self.host)
                go, text = self.notice({fact: value})
                self.assertEqual(go, BLACK)
                self.assertIn('This game cannot be played with this GPU driver (System): nothing is drawn', text)
                self.assertIn('pick another driver that has what is missing', text)
                self.assertNotIn(MAY, text)
        go, text = self.notice(only={'driver.custom': '', 'vk.instance': '1.3.0', 'error': 'vkCreateInstance returned -9'})
        self.assertEqual(go, BLACK)
        self.assertIn('nothing is drawn', text)

    def test_everything_else_reads_as_before(self):
        others = [h for h in self.host if h not in NO_DEVICE and h not in PLACED and h != 'android.sdk']
        self.assertIn('ext.VK_KHR_swapchain', others)
        for fact in others:
            with self.subTest(fact):
                self.assertEqual(self.notice({fact: None}), [TRY, self.missing(fact) + '.  ' + MAY + ' A custom GPU driver (Settings › GPU driver) may help.'])
        self.assertEqual(self.notice(ram=4), [TRY, 'Missing: Memory.  ' + MAY + ' A custom GPU driver (Settings › GPU driver) may help.'])
        self.assertEqual(self.notice({'gpu.vendor': '0x144d'}, ram=4), [TRY, 'Missing: Memory.  ' + MAY])
        for fact in PLACED:
            go, text = self.notice({fact: None})
            self.assertEqual(go, BLACK)
            self.assertIn('Pick a custom driver that has placed memory maps in Settings › GPU driver', text)
        go, text = self.notice({'gpu.name': 'Mali-G715', 'gpu.vendor': '0x13b5', 'vk.api': '1.1.0', PLACED[1]: None, PLACED[2]: None})   # both: Mali's own words, as certain
        self.assertEqual(go, BLACK)
        self.assertIn('Install a PanVK driver', text)
        self.assertNotIn('cannot be played', text)

    def missing(self, fact):
        title = re.search(r'new Req\(true, "' + re.escape(fact) + r'", "[^"]*", "([^:"]+)', (APP / 'app/Readiness.java').read_text(encoding='utf-8'))
        assert title is not None
        return 'Missing: ' + title.group(1)

    def test_the_driver_it_names(self):
        old = {'vk.api': '1.1.295', 'driver.custom': 'v863'}
        self.assertIn('with this GPU driver (Qualcomm 863.1):', self.notice(old, picked='Qualcomm 863.1')[1])
        self.assertIn('with this GPU driver (v863):', self.notice(old, picked='Turnip', by='line')[1])   # a user's line picked it, not the launcher
        self.assertIn('with this GPU driver (System):', self.notice({**old, 'driver.custom': ''}, picked='Turnip', by='line')[1])
        # the picked one did not load, and the phone's own driver has no Vulkan 1.3 (#2074): one notice for both, and nothing in it that says "may"
        go, text = self.notice({'vk.api': '1.1.128', 'driver.custom': '', 'driver.requested': 'Turnip_T31v1'}, picked='T31v1')
        self.assertEqual(go, BLACK)
        self.assertIn("The picked GPU driver (T31v1) did not load, and this game cannot be played with the phone's own driver: nothing is drawn", text)
        self.assertEqual(text.count('did not load'), 1)
        self.assertNotIn(MAY, text)

    def test_what_helps(self):
        xclipse = {'gpu.name': 'Samsung Xclipse 920', 'gpu.vendor': '0x144d', 'vk.api': '1.1.179'}
        text = self.notice(xclipse)[1]
        self.assertIn('this phone cannot play it yet', text)
        self.assertNotIn('pick another driver', text)
        self.assertIn('pick another driver', self.notice({'gpu.name': 'Mali-G710', 'gpu.vendor': '0x13b5', 'vk.api': '1.2.0', 'driver.custom': 'panvk'}, picked='panvk')[1])

    def test_android_12(self):   # its own words stay; the button is as certain as the facts are
        go, text = self.notice({'vk.instance': '1.1.0'}, sdk=31)
        self.assertEqual(go, BLACK)
        self.assertIn('Android 12: games need Android 13 or newer', text)
        self.assertNotIn('cannot be played', text)
        go, text = self.notice(sdk=32)
        self.assertEqual(go, TRY)
        self.assertIn('Android 12: games need Android 13 or newer', text)

    def test_a_game_with_its_own_vulkan(self):   # Hades makes its own device: the host's needs say nothing certain about it
        self.assertEqual(self.notice({'feature.dynamicRendering': '0'}, kind='guest'),
                         [TRY, 'Missing: Dynamic rendering.  ' + MAY + ' A custom GPU driver (Settings › GPU driver) may help.'])


if __name__ == '__main__':
    unittest.main()
