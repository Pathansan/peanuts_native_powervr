# Changelog of the PowerVR edition

What each `vX.Y.Z.W-powervr` release changed. CI takes a new release's notes from its section here (`.github/workflows/build-apk.yml`), so add one
whenever `VERSION` changes. Earlier releases: [GitHub releases](https://github.com/Pathansan/peanuts_native_powervr/releases).

## v0.2.3-powervr

Everything from [Peanuts Native 0.2.3](https://github.com/igawa6/peanuts-native/releases/tag/v0.2.3-1), and a fix for ZeroFG on PowerVR. The PowerVR
changes of the earlier releases are all still in.

### New from Peanuts Native 0.2.3

- **Peanuts Native Kits (`.pnk`):** games get fixes and support without a new app version.
- **A new in-game menu,** with a frame rate slider, a save timeline and a page that shows what holds the game back.
- **Frame generation without an extra file:** choose Off, ZeroFG or LSFG, also while you play.
- Many fixes for crashes, saves, controllers and builds. The full list and everyone who made it are in the
  [0.2.3 release notes](https://github.com/igawa6/peanuts-native/releases/tag/v0.2.3-1).

### Fixes

- **Turning on frame generation (ZeroFG) should no longer close the game on PowerVR.** The GPU could be told to wait for a game frame that had not been
  sent to it yet, and it then waited for good. The cause was found in the logs of Crisis Core and Mario Kart 8 Deluxe.

### Good to know

- **The ZeroFG fix has not been confirmed on a phone yet.** If a game still closes with frame generation on, turn it off and send the game's log.
- The games measured for the earlier releases have not been measured again with 0.2.3.
- Install it over your current app. Do not uninstall first: that deletes your saves and built games.
- Mario Kart 8 Deluxe's small dark square in the top left corner during a race is still open.
- The app's own update check follows upstream, so install this APK by hand.

## v0.2.2.5-powervr

Faster Crisis Core and DRAGON QUEST VII, and complete pictures in more games. Measured on the Pixel 10 Pro XL (Tensor G5, PowerVR DXT-48-1536), with
no change to resolution, effects or shader precision.

### Performance

- **CRISIS CORE –FINAL FANTASY VII– REUNION went from 20 to 31 fps** in the briefing room, docked at 1280x720. One Unreal Engine light shader took half of
  the GPU's time (`DM_VK_PVR_ONE_LANE`).
- **DRAGON QUEST VII Reimagined went from 22 to 42 fps** at Pilchard Bay, docked. The game waited for the GPU to report results that are already known
  (`DM_VK_OQ_CONST_NOW`). Its cap is 30 fps by default: raise it in the game's settings to see more.
- Both are on by default with PowerVR's driver.

### Fixes

- **DRAGON QUEST VII's scenery is no longer black** on a first start, before the phone has kept the game's compiled shaders.
- **Crisis Core 1.0.4 has all its shaders.** Some things were not drawn with this update.
- **Mario Kart 8 Deluxe 3.0.5 draws its picture.** It was a black screen: the app knew only 4.0.0's and 4.0.1's shaders. A race at Mario Kart Stadium runs at
  36 to 41 fps, docked.

### Good to know

- **Build Crisis Core and Mario Kart 8 Deluxe 3.0.5 again after this update**, so the missing shaders are added.
- Mario Kart 8 Deluxe shows a small dark square in the top left corner during a race. Its cause is not known yet.
- Crisis Core and DRAGON QUEST VII were measured standing still in one spot, Mario Kart 8 Deluxe in one race. Long sessions are not tested.
- To compare or go back, set `DM_VK_PVR_ONE_LANE=0` and `DM_VK_OQ_CONST_NOW=0` in the advanced settings.
- The app's own update check follows upstream, so install this APK by hand.

## v0.2.2.4-powervr

Faster heavy scenes, fixed textures and builds that no longer get stuck. Measured on the Pixel 10 Pro XL (Tensor G5, PowerVR DXT-48-1536), with
no change to resolution, effects or shader precision.

### Performance

- **Persona 5 Royal's title screen went from about 20 to 57-60 fps.** The first playable area, the casino, runs at 60 fps, and at about 40 once the
  phone is hot.
- **The Legend of Zelda: Tears of the Kingdom went from about 22 to 27-30 fps** in the open-world spot tested. It is not a locked 30 yet: the GPU is
  the limit now, and the frame rate drops as the phone warms up.
- The cause was general: PowerVR's driver gives memory the CPU reads slowly (8-9 ns a read, where cached memory takes about 1). A game's command memory
  (`DM_VK_CMD_SHADOW`) and the memory pools it asks to have cached (`DM_VK_POOL_CACHED`) are now in memory the CPU caches. Both are on by default
  with PowerVR's driver, for every game.
- Breath of the Wild and Pokémon Legends: Arceus stay at 30 fps, their cap.

### Fixes

- **Builds no longer get stuck on another install's job.** Two installs of the app share a game's work folder, and one could take up the other's
  half-finished build, stall, and ask for Resume.
- **Large games build much faster:** Tears of the Kingdom took more than 107 minutes and now takes about 13, with the same result.
- **Small grey squares in textures are gone** in games with BC7 textures, with the default texture setting.
- **Pink pictures are gone** where a game copies compressed textures from a buffer, such as FINAL FANTASY RESONANCE's logos and brightness screen.

### Good to know

- Tested in the five games named here, for a few minutes each. FINAL FANTASY RESONANCE was tested in its opening screens only. Long sessions and
  other games are not tested yet.
- To compare or go back, set `DM_VK_CMD_SHADOW=0` and `DM_VK_POOL_CACHED=0` in the advanced settings.
- The app's own update check follows upstream, so install this APK by hand.

## v0.2.2.3-powervr

Smoother heavy scenes on the Pixel 10 Pro XL (Tensor G5, PowerVR DXT-48-1536), with no change to resolution, effects or shader precision.

### Performance

- **The Legend of Zelda: Breath of the Wild went from about 24 to 30 fps (the game's cap)** in the open-field spot tested. GPU work fell from 36-37 to about 27 ms a frame. Villages and fights are not measured yet.
- **Less GPU waiting:** a very long render pass is now split while it is recorded, but only when the GPU has finished everything it was given (`DM_VK_CHUNK_DRY`, 150 draws on PowerVR).
- **More overlap between passes:** on PowerVR, a pass's geometry work can start while the pass before it is still shading (`DM_VK_TBDR_BARRIER`, now on by default).
- Both apply to every game. Pokémon Legends: Arceus showed no visible gain in the field tested, which already ran at about 30 fps. Other games are not measured yet.

### Fixes

- Scratch memory is flushed only after it is completely written. Before, the GPU could read stale data on PowerVR.
- Writes to storage buffers are tracked by default again, as in upstream.
- The BCn texture dialog matches the app's other dialogs, its help text is plainer, and outdated settings rows are gone.

### Good to know

- Long sessions are not tested for heat yet. Breath of the Wild still held 30 fps with the phone warm (thermal status 2).
- To compare or go back, set `DM_VK_CHUNK_DRY=0` and `DM_VK_TBDR_BARRIER=0` in the advanced settings.
- The app's own update check follows upstream, so install this APK by hand.

How the frame time was found and measured: [Pixel 10 PowerVR guide](https://github.com/Pathansan/pixel10-tensor-g5-powervr-dxt-guide/blob/main/docs/05-gpu-idle-gaps-and-frame-time.md).
