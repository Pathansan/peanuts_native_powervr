// PEANUTS: whose job a job.json is (SharedJob) on the JVM; peanuts/tests/test_build_queue.py compiles and runs it
package dev.peanuts.build;

import java.io.File;
import java.nio.file.Files;

/** Two installs of the app and one job.json beside the game file (prints "ok" or throws; args[0]: a folder to write in) */
public final class SharedJobJvmTest {
    private static final String MAIN = "dev.nxnative.android.peanuts", DEV = "dev.nxnative.android.dev";

    private static void same(Object want, Object got, String what) {
        if (!want.equals(got)) throw new AssertionError(what + ": want <" + want + ">, got <" + got + ">");
    }

    public static void main(String[] args) throws Exception {
        File dir = new File(args.length > 0 ? args[0] : System.getProperty("java.io.tmpdir"), "sharedjob-test");
        Files.createDirectories(dir.toPath());
        File dev = new File("/storage/emulated/0/Android/data/" + DEV + "/files/packs/01007EF00011E000"), main = new File(dev.getPath().replace(DEV, MAIN));
        File shared = new File("/storage/emulated/0/ROMS/Switch/packs/01007EF00011E000");
        long now = 1_797_666_000_000L, min = 60_000;

        same(DEV, SharedJob.owner(dev.getPath()), "owner");
        same("", SharedJob.owner(shared.getPath()), "a shared folder is nobody's");
        same("", SharedJob.owner("/storage/emulated/0/Android/data"), "no package");
        same("", SharedJob.owner(null), "no path");
        same(DEV, SharedJob.owner("/storage/ABCD-1234/Android/media/" + DEV + "/packs/x"), "a card's media folder");
        same("Peanuts Dev", SharedJob.appName(dev), "its name");

        // Breath of the Wild, 2026-12-18: Dev's job stopped, the main app took it up and stopped with a FileNotFoundError in Dev's files
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "failed", "", now - min, MAIN, now), "a failed one");
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "paused", "timeout", now - min, MAIN, now), "Android's pause");
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "paused", "user", now - min, MAIN, now), "the player's pause");
        same(SharedJob.OURS, SharedJob.look(dir, dev, "failed", "", now, DEV, now), "its own app goes on with it");
        same(SharedJob.OURS, SharedJob.look(dir, shared, "paused", "user", now, MAIN, now), "a shared folder, as before");
        // one that runs, without a heartbeat (an older install): by its last save
        same(SharedJob.BUSY, SharedJob.look(dir, dev, "running", "", now - 10 * min, MAIN, now), "an older install scans without a save");
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "running", "", now - 40 * min, MAIN, now), "killed long ago");
        // with one: a scan with no save for an hour, then the app ends
        SharedJob.beat(dir, DEV, now - 30_000);
        same(SharedJob.BUSY, SharedJob.look(dir, dev, "running", "", now - 60 * min, MAIN, now), "the heartbeat counts, not the save");
        same(SharedJob.BUSY, SharedJob.look(dir, dev, "paused", "thermal", now - 60 * min, MAIN, now), "a heat pause goes on by itself");
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "paused", "user", now, MAIN, now), "a pause of the player's is not a build");
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "running", "", now, MAIN, now + 5 * min), "the heartbeat stopped");
        SharedJob.beatEnd(dir, MAIN);
        same(SharedJob.BUSY, SharedJob.look(dir, dev, "running", "", now, MAIN, now), "the other app's end is not this one's");
        SharedJob.beatEnd(dir, DEV);
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "running", "", now, MAIN, now), "its wait ended");
        // the main app's heartbeat says nothing of Dev's job
        SharedJob.beat(dir, MAIN, now);
        same(SharedJob.LEFT, SharedJob.look(dir, dev, "running", "", now - 40 * min, MAIN, now), "another package's heartbeat");
        Files.write(new File(dir, SharedJob.BEAT).toPath(), new byte[] {1, 2, 3});
        same(0L, SharedJob.beatOf(dir, DEV), "damaged");
        SharedJob.beat(new File(dir, "missing/folder"), DEV, now);   // no throw
        same(SharedJob.LEFT, SharedJob.look(dir, main, "done", "", now, DEV, now), "a done one is nobody's work");
        System.out.println("ok");
    }
}
