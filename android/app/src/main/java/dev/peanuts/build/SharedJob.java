// PEANUTS: a build's job.json lies beside the game file, where two installs of the app (Peanuts and Peanuts Dev) see the same one
package dev.peanuts.build;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/**
 * Whose job a job.json is, and whether its app builds it now. A job writes into its pack folder, and one in another install's own files
 * (Android/data/&lt;package&gt;) cannot be read or written by this app: going on with it stopped with a FileNotFoundError (Breath of the Wild, Legends Arceus),
 * and an unfinished one refused this app's build for good. Such a job is left to its app while that one builds, else a new job takes its place.
 *
 * The packer may work for many minutes without a save of job.json (a scan of 300,000 files), so the app that waits for a job writes a small file beside it
 * every {@link #BEAT_MS}: {@link #beat}. No Android classes: SharedJobJvmTest runs it
 */
public final class SharedJob {
    /** What to do with a job found beside the game file: this app's (or one in a shared folder), another install's that builds now, another install's left unfinished */
    public static final int OURS = 0, BUSY = 1, LEFT = 2;

    static final String BEAT = "building";
    static final long BEAT_MS = 20_000, BEAT_OLD_MS = 120_000;
    /** An install without the heartbeat (0.2.2.3 and older): its running job counts as alive this long after its last save */
    static final long SAVE_OLD_MS = 30 * 60_000;

    private SharedJob() { }

    /** The package whose own files path is in (…/Android/data/&lt;package&gt;/…, also media and obb), "" for a shared folder */
    public static String owner(String path) {
        String[] p = path == null ? new String[0] : path.split("/+");
        for (int i = 0; i + 3 < p.length; i++)
            if (p[i].equalsIgnoreCase("Android") && (p[i + 1].equalsIgnoreCase("data") || p[i + 1].equalsIgnoreCase("media") || p[i + 1].equalsIgnoreCase("obb"))) return p[i + 2];
        return "";
    }

    /** Whether the pack folder is in another install's own files */
    public static boolean foreign(File pack, String self) {
        String o = owner(pack == null ? "" : pack.getPath());
        return !o.isEmpty() && !o.equals(self);
    }

    /** What to do with the job of dir (job.json's folder): state and reason as it has them, updated: its last save (ms), self: this app's package */
    public static int look(File dir, File pack, String state, String reason, long updated, String self, long now) {
        if (!foreign(pack, self)) return OURS;
        if ("done".equals(state)) return LEFT;
        // a heat or battery pause is the packer's own: it goes on by itself
        boolean on = "running".equals(state) || "paused".equals(state) && ("thermal".equals(reason) || "battery".equals(reason));
        if (!on) return LEFT;
        long beat = beatOf(dir, owner(pack.getPath()));
        return beat > 0 ? recent(beat, now, BEAT_OLD_MS) ? BUSY : LEFT : recent(updated, now, SAVE_OLD_MS) ? BUSY : LEFT;
    }

    /** A time from the last `old` ms. One ahead of the clock (the clock was set back) is recent only within that span too */
    private static boolean recent(long t, long now, long old) { return Math.abs(now - t) < old; }

    /** The app `self` waits for the job in dir now. A write that fails is no reason to stop a build */
    public static void beat(File dir, String self, long now) {
        try { Files.write(new File(dir, BEAT).toPath(), (self + "\t" + now).getBytes(StandardCharsets.UTF_8)); } catch (IOException | RuntimeException e) { /* as without it */ }
    }

    /** The wait of self for the job in dir is over: the other install need not wait BEAT_OLD_MS */
    public static void beatEnd(File dir, String self) {
        if (beatOf(dir, self) > 0) beat(dir, self, 1);
    }

    /** When pkg last wrote that it builds the job in dir, 0 when the file is not there, damaged or another package's */
    static long beatOf(File dir, String pkg) {
        try {
            String[] s = new String(Files.readAllBytes(new File(dir, BEAT).toPath()), StandardCharsets.UTF_8).split("\t", -1);
            return s.length == 2 && s[0].equals(pkg) ? Long.parseLong(s[1]) : 0;
        } catch (IOException | RuntimeException e) { return 0; }
    }

    /** The other install's name for the player */
    public static String appName(File pack) {
        String o = owner(pack == null ? "" : pack.getPath());
        return o.equals("dev.nxnative.android.dev") ? "Peanuts Dev" : o.equals("dev.nxnative.android.peanuts") ? "Peanuts Native" : "Another copy of the app (" + o + ")";
    }
}
