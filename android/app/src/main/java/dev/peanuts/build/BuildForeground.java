// PEANUTS: the foreground service type of the app's long jobs
package dev.peanuts.build;

import android.content.pm.ServiceInfo;
import android.os.Build;

/**
 * A build is work the player started and waits for, and one game can take hours. Android 15+ ends a dataSync service after 6 hours a day, counted over all of
 * the app's services together, and refuses the next start until the app is opened: builds stopped "Paused: Android allows only so much background work a day".
 * specialUse (Android 14+, declared with its reason in the manifest) has no such limit. Android 12 and 13 do not know the type, and have no limit for dataSync
 */
public final class BuildForeground {
    public static final int TYPE = Build.VERSION.SDK_INT >= 34 ? ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE : ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC;

    private BuildForeground() { }
}
