# PowerVR 1080p Performance — Next Session Handoff

**Last updated:** 2026-12-08  
**Repo / Branch:** `Pathansan/peanuts_native_powervr` — **`dev`** (HEAD `4cd6f590`, CI Run #65 `success`, `dev-latest` APK ready)  
**Device:** Pixel 10 Pro XL (`58181FDCQ0035M`), PowerVR D-Series DXT-48-1536 MC1 (`26.1@6967606`, `driver_id = 7`)  
**Test App:** `dev.nxnative.android.dev` — `01001F5010DFA000` (Pokémon Legends: Arceus, `/storage/emulated/0/ROMS/Switch/Pokémon Legends Arceus/Pokémon Legends Arceus.nup`)

---

## 1. Commits Landed on `dev` This Session

1. **`75f13961`** — `vk_android/ui: fix BCn fallback stride, OOM leak, and transcode help text` (`vka_tex.c`, `GameHelp.java`, `SettingsHelp.java`).
2. **`675c61cb`** — `vk_android: add TBDR LOAD_OP/STORE_OP_DONT_CARE lookahead and pass stats` (`vka.h`, `vka_tex.c`, `vka_draw.c`, `vka_exec.c`, `docs/env_switches.tsv`).
   - Added `load_dc` / `store_dc` bitmasks to `rpkey` (folded `rd_only` into them, removed `clear >> 10`).
   - Added `DM_VK_TBDR_LOAD_DC`, `DM_VK_TBDR_STORE_DC`, `DM_VK_TBDR_LOG` env switches.
3. **`b54dd238`** — `vk_android: broaden TBDR LOAD_OP_DONT_CARE to OP_DRAW_IDX quads and log rejection reasons` (`vka_draw.c`).
4. **`fe0e467e`** — `vk_android: scan SPIR-V for OpKill (LOAD_DC) and add cross-submit depth/stencil STORE_DC` (`vka.h`, `vka_shader.c`, `vka_draw.c`).
   - Replaced `DMSH_VK_F_EARLY_Z` with `spv_has_kill()` (`OpKill` 252 / `OpTerminateInvocation` 4416 / `OpDemoteToHelperInvocation` 5380) → `s->no_kill`.
   - Added per-aspect `ever_loaded` (depth/stencil/color) and `store_warm >= 2` warmup guard on `vka_img`.
5. **`4cd6f590`** — `vk_android: add pass-break, copy/clear, and ez_at counters to DM_VK_TBDR_LOG` (`vka.h`, `vka_draw.c`, `vka_exec.c`).
   - Splits `ez` vs `ez_at` (`DMSH_VK_F_ALPHA_TEST`), adds `end(...)` pass-break histogram and `ops(...)` copy/clear breakdown.

---

## 2. Measured Baseline in Busy Village (1080p, `fe0e467e`)

From `01001F5010DFA000-20261208-150133.log` (frame `2687`, `DM_VK_CHUNK=150`, `DM_VK_CHUNK_PASS=0`):

- **FPS / GPU:** **`18.1–20.8 fps`**, **`GPU busy p50/p90 = 43.3 / 55.7 ms`** (`840` draws, `133` passes, `77` copies/clears, `95` barriers, `thermal 0`, `headroom 0.56`).
- **CPU / Replay (`39.9 ms` / frame):**
  - Replay thread on-core: `13.7 ms`; encoder thread on-core: `15.0 ms`.
  - **`commit = 30.4 ms`** (`encoder drain = 14.5 ms` + `queue submit = 15.8 ms`; `all queue submits = 3.5 / frame`, `driver = 30.0 ms`).
  - **Note on `vka_enc.c` `"part submits"`:** that figure counted **every** `vka_enc_call()`, not `vkQueueSubmit` calls (`3.5 / frame` here). In this game nearly all are transform feedback captures: a Moto G56 log of 2026-12-27 has 3,190,288 calls for 1,507,328 captures, a begin and an end each and some 12 others a frame. The pace line now names them apart: `part ends and begins`, `capture binds`, `capture begins`, `capture ends`, `other host calls`.
- **TBDR stats (60 frames):**
  ```
  passes=3979 color(L=4999 C=840 DC=360 storeDC=360) depth(L=1260 C=240 DC=0 storeDC=0) chunk_splits=0 rej(prim=360 ez=3199 at=0 vpsc=0 blend=0 mask=0 df=0)
  ```
  - **Depth reloads:** `depth(L=1260 C=240)` = **4 depth clears/frame vs. 21 depth reloads/frame** across the `133` passes.
  - **`ez=3199`:** ~53 passes/frame were blocked solely by `OpKill` in fragment shaders.

---

## 3. Immediate Next Steps

### Step 1: Pull `4cd6f590` Village Breakdown (No Code Changes Needed)
1. Download `dev-latest` (Run #65, `4cd6f590`) and `adb -s 58181FDCQ0035M install -r`.
2. Write `/sdcard/Android/data/dev.nxnative.android.dev/files/env.txt`:
   ```
   DM_VK_CHUNK=150
   DM_VK_CHUNK_PASS=0
   DM_VK_TBDR_LOG=1
   DM_VK_TBDR_LOAD_DC=1
   DM_VK_TBDR_STORE_DC=1
   ```
3. Launch `dev.nxnative.android.dev`, load into the busy village, and inspect `tbdr stats` in the latest log:
   - **`ez` vs `ez_at`:** If `ez_at` dominates, `OpKill` is from translator-injected dynamic alpha test (safe to bypass when `d->color.alpha_func == NVN_ALPHA_FUNC_ALWAYS` and no guest `OpKill` exists, or verify by checking 1–2 dumped FS SPIR-Vs with `PN_PVRC_DUMP_FS=1`).
   - **`end(...)` histogram (`rt`, `bh`, `ub`, `dl`, `im`, `ch`, `cl`, `br`, `st`, `oth`):** Identify the top 1–2 causes breaking passes and forcing the 21 depth reloads/frame.
   - **`ops(...)` breakdown (`cc`, `ccm`, `cds`, `ctex`, `b2t`, `t2b`, `t2t`):** Identify what makes up the `77` copies/clears and whether `ctex` (`OP_CLEAR_TEX`) or `ccm` can be folded into passes.

### Step 2: Attack CPU `encoder drain` (`14.5 ms` / frame)
1. Implement a **dedicated submit thread** owning `VkQueue` exclusively (`vkQueueSubmit` + `vkQueuePresentKHR` via a bounded ring of ~16–32 entries), keeping `vkEndCommandBuffer` on the encoder thread and draining only on synchronous readbacks/teardown.
2. Verify `encoder drain` drops from `14.5 ms` toward `< 2 ms` and check whether PowerVR's driver serializes `vkCmd*` recording against `vkQueueSubmit` on an internal mutex.
3. Also A/B test `DM_VK_CHUNK=250` and `300` vs `150` to map the PowerVR submit scaling curve.

---

## 4. Rules & Guardrails
- Push **only** to `dev` (never `main`); CI signs `dev-latest` via GitHub Secrets.
- Run `python -m unittest packer/tests/test_auto_defaults.py packer/tests/test_docs.py` after changes.
- Never touch `/sdcard/Android/data/dev.nxnative.android.dev/files/saves/`.
- Always remove temporary `env.txt` and run `adb shell am force-stop dev.nxnative.android.dev` after tests.
