# PowerVR (Pixel 10 Pro XL) Investigation & Handoff Notes

**Device:** Google Pixel 10 Pro XL (`58181FDCQ0035M`), Google Tensor G5  
**GPU / Driver:** PowerVR D-Series DXT-48-1536 MC1, PowerVR D-Series Vulkan Driver `26.1@6967606` (`driver_id = 7`, `VK_DRIVER_ID_IMAGINATION_PROPRIETARY`)  
**Test App:** `01001F5010DFA000` (Pokémon Legends: Arceus)

---

## 1. Branch & PR Status

- **`pr/powervr-bcn-defaults`** (pushed to `Pathansan/peanuts-native`, clean & ready for upstream PR):
  - Based on `origin/main` `663e598b` (Peanuts Native `0.1.11`).
  - Commit `19b62ae2`: `peanuts: add software BC1-BC7 fallback with BC7->ASTC4x4 transcoding` (`pn_bcdec.cpp`, `peanuts_bcdec.h`, `vka.h`, `vka_tex.c`).
  - Commit `cb0d2151`: `vk_android: add PowerVR defaults (CS_WARM, PUSH_DELTA, CLASSIC_RP)` (`vka_auto.h`, `vka_dev.c`, `vka_draw.c`, `vka_pso.c`, `docs/advanced_settings.tsv`, `dm/tools/tests/test_auto_defaults.py`, `android/README.md`).
  - Verified: `python -m unittest dm/tools/tests/test_auto_defaults.py` (3/3 passed) and `python dm/tools/docs_symptoms.py` (0 errors, 1111 symptoms).
- **`main`** (working/diagnostic branch on `Pathansan/peanuts-native`):
  - Contains `.github/workflows/build-apk.yml` (publishes APK to `dev-latest` GitHub release).
  - Contains diagnostic env vars (not on `pr/powervr-bcn-defaults`): `PN_PVRC_SW_BC`, `PN_PVRC_LOG_DIAG`, `PN_PVRC_ID_SWIZZLE`, `PN_PVRC_ZERO_69`, `PN_PVRC_DUMP_FS`, `PN_PVRC_ZERO_ATT`, and `DM_VK_GPUPROF` `NK=16`.

---

## 2. Verified Fixes & Performance Measurements

- **Software BC1–BC7 + 4-thread `BC7 -> ASTC 4x4` (`pn_bcdec.cpp`):**
  - PowerVR reports `textureCompressionBC = 0` and `textureCompressionASTC_LDR = 1`.
  - BC1–BC5 decode to `RGBA8`, BC6H to `RGBA16F`, BC7 transcodes on 4 threads to `ASTC 4x4` (with `RGBA8` fallback if ASTC is unavailable).
  - Visuals match `RGBA8` identically, with 4× lower BC7 memory/bandwidth and zero 1.5s upload stalls.
- **`DM_VK_CS_WARM=1` (`vka_auto.h`):** Enabled automatically for `driver_id=7`.
- **`DM_VK_PUSH_DELTA=1` (`vka_auto.h`):** Verified `partial pushes (DM_VK_PUSH_DELTA) wrote 41 % of their descriptors` (59% fewer descriptor writes).
- **`DM_VK_CLASSIC_RP=1` (`vka_auto.h`):** Improved FPS from `19.1–19.9 fps` (`GPU busy p50 37.0–40.5 ms`) to `20.1–21.4 fps` (`GPU busy p50 34.9–37.2 ms`).

---

## 3. Solved: Cyan Hut / Cart / Rocks / Tree Trunks (`ha_standard` / `ha_light#var72`)

### Symptom
The hut, cart, rocks, and tree trunks rendered **teal/cyan**, while barrels, ground, hills, grass, tree leaves, characters, and UI rendered with normal colors.

| Before (`DM_VK_PVR_FF_FIX=1` / unpatched) | After (`DM_VK_PVR_FF_FIX=2` + `DM_VK_PVR_BC_FIX=1`) |
|---|---|
| ![Before](../images/arceus-powervr-before.png) | ![After](../images/arceus-powervr-after.png) |

### Exact Root Cause
1. **Lighting / Fresnel Amplification (`ha_light#var72`, `73f1192ee209ab42`):**
   - `PN_PVRC_LIGHT_DIAG=6` (outputting the pre-fog lit color right before the rim-fog/height-fog stage) rendered the hut, cart, rocks, and tree trunks in normal brown, proving G-buffer albedo (`c1`) and direct lighting were uncorrupted.
   - `ha_light#var72` computes a Fresnel rim-fog factor `(1 - max(dot(N, V), 0))^power` (`%4834`) and blends in sky-teal rim fog (`%4692`–`%4694`, `rim_intensity = 0.8` on `ha_standard` props).
   - `PN_PVRC_PEEK_C2` showed the G-buffer normal `c2` on the hut was `(11, 195, 8, 237)`, which decodes to `N = (-0.577, -0.140, -0.805)` (`N.z < 0`, pointing away from the camera while `V.z > 0`), making `dot(N, V) <= 0` across entire front-facing surfaces and saturating the Fresnel rim fog to 80% sky-teal everywhere.
2. **G-Buffer Normal Flip Failure (`b7a1b218f3566864`, `6ecb594e764100a2`, `25e8e57a8bfdfbee`, `acb7e105025372eb`, `f57fa70a7190df7b`, `4940f9f3f630090d`):**
   - All 6 G-buffer fragment shaders load `gl_FrontFacing`, select `-1` (`0xFFFFFFFF`) or `0` (`0x00000000`), and round-trip that integer through a float virtual register before converting back to `float` to choose `+N` vs `-N`:
     ```spirv
     %ff   = OpLoad %bool %gl_FrontFacing
     %mask = OpSelect %int %ff %int_n1 %int_0
     %freg = OpBitcast %float %mask
     ...
     %iret = OpBitcast %int %freg
     %fval = OpConvertSToF %float %iret
     ```
   - On PowerVR D-Series (`26.1@6967606`), `0xFFFFFFFF` is an IEEE-754 NaN bit pattern that gets canonicalized during the `float` round-trip (turning `-1` into `+0x7FC00000`), and dynamic `gl_FrontFacing` with negative viewport height (`1920x-1080`) + `VK_FRONT_FACE_CLOCKWISE` still caused front-facing surfaces to take the `-N` branch.
   - Verified with `DM_VK_PVR_BC_FIX=1` + `DM_VK_PVR_FF_FIX=2` (`c2` hut normal flipped to `(176, 120, 187, 237)`, hut/cart/rocks/tree trunks render normal brown/grey).

### Fix (`dm/gfx/vk_android/vka_shader.c`)
- **`pvr_bitcast_roundtrip` (`DM_VK_PVR_BC_FIX`, default `1` on PowerVR `driver_id = 7`):** Bypasses `OpBitcast %int32 (OpBitcast %float32 %src_int32)` directly to `%src_int32` so NaN-shaped integer bitmasks (`0xFFFFFFFF`) never enter a float register.
- **`pvr_invert_frontfacing` (`DM_VK_PVR_FF_FIX`, default `2` on PowerVR `driver_id = 7`):** Forces `gl_FrontFacing` to `true` (`raw || !raw`, mode `2`; mode `1` inverts, mode `3` forces `false`, mode `0` disables) in fragment shaders on PowerVR.

---

## 4. Solved: GPU Frame Time Bottleneck (`DM_VK_GPUPROF` / `DM_VK_TF_BATCH`)

### Root Cause
In `DM_VK_GPUPROF=30 DM_VK_GPUPROF_LIST=1`:
- Every character/Pokémon skinning draw runs a `Begin → Draw → End` transform feedback sequence inside a `64x64x1 c0:76..c5:76` (`RGBA32F`) pass under `rasterizerDiscardEnable`.
- `vka_tf_state` (`End`/`Pause`) previously called `vka_rp_end()` after every single draw, splitting back-to-back skinning draws into 19–44 separate `64x64` 6-attachment `RGBA32F` render passes (`25.19 ms` in village) and 19–44 `vka_tf_flush` barriers + copies (`6.57 ms` in village).

### Fix (`dm/gfx/vk_android/vka_tf.c`, `vka_tf.h`, `vka_draw.c`, `vka_mem.c`, `vka_fd_alias.h`)
- **`DM_VK_TF_BATCH` (default `1`):** Queues the 32-byte control-buffer writes (`g_ctl_pend`) in `vka_tf_state` alongside `g_pend` and flushes them together in `vka_tf_flush` when the pass actually ends (or before a non-TF draw / barrier), collapsing 19–44 separate `64x64` TF passes into 1 pass.
- **`DM_VK_TF_DIRECT` (default `1`):** Adds `VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT` to guest pool buffers (`vka_mem.c`, `vka_fd_alias.h`) when `V.xfb` is enabled, binding guest TF destination buffers directly in `vkCmdBindTransformFeedbackBuffersEXT` whenever contiguous in placed guest RAM—eliminating the staging buffer, `vkCmdCopyBuffer`, and `TRANSFORM_FEEDBACK → TRANSFER` barrier (`2.9–6.3 ms`).
- **Verified on Pixel 10 Pro XL (`58181FDCQ0035M`, commits `358637b` + `5a93cf8`):**
  - `DM_VK_TF_BATCH`: collapsed 19 separate `64x64` passes into **1 `64x64` pass** (`0.515–1.511 ms`).
  - `DM_VK_TF_DIRECT`: confirmed `0 ranges copied into the game's buffers so far, direct=1`; on the beach/field scene, `GPU busy p50` dropped to **`20.1–22.2 ms`**, `vkQueueSubmit` driver CPU time dropped to **`4.2–4.3 ms`** (`< 1.3 ms` replay `queue submit`), and frame rate reached **`37.9–39.6 fps`** (`25.3–26.4 ms`).

---

## 5. PowerVR Fork (`dev`) Workflow, Signing & Transcoding Options

- **Repo & Branch policy:** Fork repo `Pathansan/peanuts_native_powervr`. All active PowerVR work, commits, and CI APK builds target **`dev`** only (do **not** push to `main`).
- **CI Caching & Persistent Signing (`.github/workflows/build-apk.yml`, `android/app/build.gradle`):**
  - `build-apk.yml` triggers on `dev`, caches Gradle, pip, NDK, `ondevice-stage`, and `ccache` (forwarded to CMake via `-DCMAKE_C_COMPILER_LAUNCHER` / `-DCMAKE_CXX_COMPILER_LAUNCHER` in `android/app/build.gradle`), and publishes `nxnative-android-peanuts.apk` to `dev-latest` (~6 min with warm cache).
  - APKs are signed using the persistent PKCS#12 keystore from GitHub Secrets (`ANDROID_KEYSTORE_B64`, `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASS`) so new `dev` builds install as in-place updates (`adb install -r` onto `dev.nxnative.android.dev`) without needing a new key. Never commit tokens, passwords, or keystores.
- **BCn Transcode (`DM_VK_BC_TRANSCODE`) & UI Picker:**
  - Exposed in **Settings → Graphics → Picture** and **Game → Graphics → Picture** (`Prefs.java`, `GameActivity.java`, `MainActivity.java`, `GameSettings.java`, `SettingsSections.java`, `GameAreas.java`, `SettingsHelp.java`, `GameHelp.java`), as well as `docs/env_switches.tsv` / `docs/advanced_settings.tsv`:
    - `0`: **CPU ASTC / BCn (default)** — `BC7 -> ASTC 4×4` (`0x53`/`0x42` block modes, `dm/peanuts/rt/pn_bcdec.cpp` with persistent `BcWorkerPool` up to 7 workers + calling thread), `BC1_RGB` (`VKA_DEC_BC1_RGB`) alpha forced to `255`.
    - `1`: **GPU RGB (compute shader)** — decodes missing hardware BC1–BC7 formats on GPU compute (`dm/gfx/vk_android/bc_decode.comp`, compiled at CMake build time via `bc_decode_spv.py`). **Eliminates multi-second CPU streaming freezes** (`frame 390` dropped from `30.1 s` to `<0.65 s`), with zero visual glitches after porting all 14 BC6H modes + bit-reversal from `bc_decoder.cpp`.
    - `2`: **Hybrid (GPU BC6H + CPU ASTC)** — `BC6H` on GPU compute, `BC7 -> ASTC 4×4` via `upload_mt` (`pn_decode_bc_rows_inline`).
- **PowerVR Device Capabilities & Verified Findings (`PowerVR D-Series DXT-48-1536 MC1`, `26.1@6967606`):**
  - **Device facts:** `memory.fdAlias=1` (zero-copy guest alias works), `sparseBinding=1`, `sparseResidencyImage2D=1`, `subgroups=128` (`0x6ff`, quad ops in all stages), `textureCompressionASTC_LDR=1`, `textureCompressionETC2=1`, `textureCompressionBC=0` (BC1–BC5 supported per `vkGetPhysicalDeviceFormatProperties`, BC6H/BC7 missing). Mali-style `DM_VK_MALI_STAGING` / `READBACK_OPT` / `single_lane` workarounds are **not** needed here.
  - **`DM_VK_PVR_FF_FIX=2`, `DM_VK_PVR_BC_FIX=1`:** Registered in `vka_auto.h` and settings TSVs (`test_auto_defaults.py` passes).
  - **`DM_VK_PVR_FP16` (Performance menu):** Keep `0` (Off) by default — tested on Arceus (`mode=1` and `mode=2`), caused horizontal/diagonal texture lines across the scene.
  - **`DM_VK_CHUNK` / `DM_VK_CHUNK_PASS`:** Keep `150` / `150` (`CHUNK=600` / `CHUNK_PASS=0` caused `vkQueueSubmit` to jump to `31.2 ms`/frame).
  - **`rasterizerDiscardEnable` `DONT_CARE` (`vka_draw.c`):** Transform-feedback passes (`d->rast_discard && !PC.n`) use `LOAD_OP_DONT_CARE` + `STORE_OP_DONT_CARE` in both `rp_obtain` and `VkRenderingInfo`.

---

## 6. Next Steps (Open 1080p Performance Work)

- **Current Arceus village baseline (`1920×1080`, `GPU RGB`):** `GPU_busy` is `55–91 ms` (~15–20 fps) across `142–143` render passes / `~900` draws / `6.5` submits (`26.1 ms` `vkQueueSubmit` driver CPU time, `15.2 ms` `encoder drain`). `ASTC 4×4` (`Hybrid`) measured nearly identical `GPU_busy` (`55.6–91.3 ms`) in the village, proving the village bottleneck is **1080p pass/ALU/tile-spill load**, not `RGBA8` vs `ASTC` texture bandwidth.
- **Recommended next experiments (without lowering 1080p):**
  1. **Deferred-begin lookahead in `vka_draw.c` for `LOAD_OP_DONT_CARE` / `STORE_OP_DONT_CARE`:** Skip `LOAD_OP_LOAD` on unblended full-screen overwrites (lighting/post) and set `STORE_OP_DONT_CARE` on transient depth/stencil (`D24S8`) and intermediate color buffers not read later in the submission, cutting DRAM tile round-trips across the 142 passes.
  2. **Test `DM_VK_CHUNK=150` + `DM_VK_CHUNK_PASS=0`** (only preventing mid-pass splits while keeping early 150-draw submits) and **`DM_VK_ENC=0`** (eliminating the `15.2 ms` `encoder drain` wait).
