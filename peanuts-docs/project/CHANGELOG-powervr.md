# Changelog of the PowerVR edition

What each `vX.Y.Z.W-powervr` release changed. CI takes a new release's notes from its section here (`.github/workflows/build-apk.yml`), so add one
whenever `peanuts/VERSION` changes. Earlier releases: [GitHub releases](https://github.com/Pathansan/peanuts_native_powervr/releases).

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
