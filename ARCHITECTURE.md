# Nightingale Architecture

Desktop (`Nightingale`, Tauri) and self-hosted web (`server`, Axum) share one Rust core (`app-core`), one transport-agnostic command contract (`app-api`), one Python ML analyzer (`app-core/analyzer/`), and one React frontend (`client/src/`).

## Module Map

| Area | Primary Modules | Responsibilities |
| --- | --- | --- |
| **Core & Config** | `app-core/src/{lib,config,cache,logging,secret}.rs` | Cached `AppConfig` (path-keyed `RwLock`), encrypted provider secrets, constant-time token comparison (`constant_time_eq`), rotating ANSI-stripped log writer, non-blocking startup housekeeping. |
| **Library DB (v5)** | `app-core/src/library_db/{migrations,schema,songs,playlists,queries,remote,rebase}.rs` | SQLite via Diesel with `busy_timeout = 5000`, atomic data-preserving migrations (v1→v5), promoted indexed columns (`origin_kind`, `online_platform`, `is_temporary`, `custom_background_id`, `has_usdx`), single-query meta counts, batched playlist replacement. |
| **Lyrics Providers** | `app-core/src/{lyrics,lyrics_netease,lyrics_cache,lrc,yrc,youtube_captions}.rs` | Sidecar LRC/eLRC, YouTube CC, LRCLIB, and optional unauthenticated NetEase Cloud Music (`music.163.com` legacy `/api` endpoints with rate limiting & `-460`/`429` circuit breaker). Positive-only 30-day cache (no negative caching). NetEase hits are ranked via `LrclibHints` with fallback to next hits. Provider lyrics are accepted directly; ASR runs strictly as fallback when no lyrics are found. |
| **Analyzer & Karaoke Pipeline** | `app-core/src/analyzer.rs`, `app-core/analyzer/{server,pipeline,roformer_split,rmvpe_pitch,qwen_asr,mms_align,ctc_align,key_detect,progress_tracker,models,gpu}.py` | Persistent loopback IPC worker with cooperative cancellation, single GPU lane (`gpu_semaphore`) overlapped with CPU key detection (`key_detect.py`), atomic `.tmp` + `os.replace` writes, parameter-scoped cache manifests (`{hash}_cache_manifest.json`), Mel-Band RoFormer + optional BS-RoFormer Karaoke 2-stage separation, 50 Hz RMVPE pitch extraction with LRU=1 realtime chunk cache, MMS-300M / wav2vec2 forced alignment, and Qwen3-ASR-1.7B no-lyrics fallback. |
| **Progress & Events** | `app-core/src/analyzer.rs`, `app-core/analyzer/progress_tracker.py`, `app-api/src/lib.rs`, `client/src-server/src/ws.rs` | Stage-keyed weighted progress reporting (determinate vs indeterminate, never fabricated), real-time WebSocket `EventBus` forwarding with guest event allowlist (`playback-queue-changed`, `playback-status-changed`, `playback-progress-changed`). |
| **LAN, Room, Queue & Remote Upload** | `app-core/src/{remote_control,remote_bg_upload,playback_queue,playback_session,media_server}.rs`, `client/src-server/src/{lib,remote,remote_bg,cors,media,upload_util,backgrounds}.rs` | Plain-HTTP LAN compatibility (`0.0.0.0:8080` server / `0.0.0.0:64449` desktop remote), RFC 1918 LAN IP auto-detection with `NIGHTINGALE_LAN_IP` / `NIGHTINGALE_REMOTE_URL` overrides, private-origin CORS, `HttpOnly; SameSite=Lax` cookies (`Secure` added automatically behind HTTPS proxies), scoped short-lived QR background upload sessions (`/bg-upload?token=...`), canonical HTTP `Range` parsing (`app_core::media_server::parse_range`). |
| **Online Import & Sign-In** | `app-core/src/{online_import,online_auth}.rs`, `client/src-server/src/online_auth.rs`, `client/src/features/sources/components/online-auth/` | YouTube & Bilibili search/import via `yt-dlp`, Bilibili QR sign-in, Netscape `cookies.txt` upload, optional desktop browser cookie import (disabled by default on self-hosted servers unless `NIGHTINGALE_ALLOW_SERVER_BROWSER_COOKIES=1`). YouTube invokes `yt-dlp` with `--no-js-runtimes --js-runtimes <deno|node>:<path>` (Deno 2.3+ preferred, Node 22+ fallback; Bilibili skips JS runtime flags). |
| **Managed Tools** | `app-core/src/tools/{mod,manifest}.rs` | Deterministic resolution (`configured` → `bundled` → `managed` → `PATH`) for `yt-dlp`, `ffmpeg`/`ffprobe`, and `deno`; parallel background bootstrap and daily GitHub Releases update checks with SHA-256 verification and atomic install. |
| **Frontend** | `client/src/` | React 19 + TanStack Query + Vite route code-splitting (`Playback`, `SettingsPage`, `LibraryPage`, `RemoteQueuePage`, `RemoteAdminPage`), lazy Three.js `ShaderVisualizer`, centralized polling constants (`shared/constants/polling.ts`), and modular Online Auth UI. |

## Runtime Topology

```mermaid
flowchart LR
    UI["React UI (Desktop / LAN Web / Phone /q)"] --> Bridge["client/src/bridge"]
    Bridge --> Tauri["client/src-tauri (IPC + Local Media 127.0.0.1)"]
    Bridge --> Server["client/src-server (Axum HTTP/WS 0.0.0.0)"]
    Tauri --> API["app-api (Command Contract & Authz)"]
    Server --> API
    API --> Core["app-core (Domain, SQLite v5, Tools, Lyrics)"]
    Core --> Analyzer["app-core/analyzer/server.py (Loopback IPC)"]
```
