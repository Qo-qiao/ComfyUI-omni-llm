# ACE Music HTTP API

The service (`acemusic serve`, default `http://127.0.0.1:23765`) is what the page and the `acemusic` command use. This page is the compact table of every request; [docs/API.md](../../../docs/API.md) has the same API with examples. Requests and replies are JSON unless noted; an error reply is `{"error": "message"}` with status 400 (a bad request, or an unknown song in a POST), 404 (an unknown song in a GET), 409 (SheetSage2 not installed), 502 (SheetSage2 failed) or 503 (models still loading).

## Contents

- [Service](#service)
- [Songs](#songs)
- [Following a song](#following-a-song)
- [Library](#library)
- [Covers](#covers)

## Service

| Request | Reply |
| --- | --- |
| `GET /api/info` | `readiness` (`warming`, `ready`, `failed`), `busy`, `current` (id of the first song being generated), `running` (ids of all songs being generated), `queued` (ids), `lm_backend`, `flash_precision`, `audio_backend`, `audio_device`, `sampling_defaults` |
| `GET /api/startup` | `models` (latest loader state per name/path/backend), `models_root`, `warmup` (per-component accumulated worker seconds and status), `hardware` (device/platform, GPUs with memory kind and total/available bytes; null fields are unavailable; Apple available memory is an estimate sampled at startup), `readiness`, `seconds` (reported loading and warmup duration; final when ready). Model states contain `name`, `path`, `backend`, `status` (`loading`, `loaded`, `failed`), measured `seconds` on completion, and `error` on failure. An empty list means no loader measurements have arrived. |
| `GET /api/service/config` | Read-only launch options (string values), resolved model/audio directories, and available runtime backend/device/precision. Used to check explicit `service start` options when reusing a service; omitted values cannot be confirmed. |
| `POST /api/shutdown` `{}` | Requests graceful service shutdown (202, `{"shutting_down":true}`); stops new generation admission and runs the same executor/worker cleanup as Ctrl-C. Acceptance is not completion. Subsequent settings writes are rejected so they cannot turn shutdown into a restart. |
| `GET /api/settings` | `models`, `audio`: the folders in use |
| `POST /api/settings` `{"models": DIR, "audio": DIR, "launch": {...}}` | Saves the folders and restarts the service on them (202). `launch` is optional and leaves the saved launch choices alone when absent: `{"mode": "auto"}` for the configuration chosen for the GPU, or `{"mode": "manual", ...}` with any of `precision`, `staged`, `low_vram`, `split_vocab`, `decoder_half`. An unknown field or a wrong type is refused. `GET /api/launch` reports the recommendation and what was applied. |
| `GET /api/desktop` | `close_to_tray`: what closing the desktop window does |
| `POST /api/desktop` `{"close_to_tray": BOOL}` | Saves it to the settings file; the service is not restarted |
| `GET /api/update` | `current` (this version), `auto` (check at start), `skipped` (a version the user skipped, or null), `checked` (whether this service has asked since it started); after a check also `latest`, `available`, `url` (the release page), `notes` and `error`. Does not reach the network |
| `POST /api/update` `{"auto": BOOL, "skip": VERSION \| null, "check": true}` | Saves `auto` and `skip` to the settings file; with `check: true` asks GitHub for the newest release (the release's `latest.json`, else the latest-release API) and returns the new status |
| `POST /api/model/initialize` `{"weight_bits": 4 \| 8 \| 16}` | Reloads the language model at another precision (MLX backend only; 202) |

## Performance profile

The local service owns one benchmark at a time. A new run requires an idle song queue. A service started for profiling alone defers normal model loading until the next generation client requests it.

| Request | Result |
| --- | --- |
| GET /api/profile/options | Locally available devices, backends, installed precisions, supported concurrency and ten selectable samples. `defaults` lists the four preselected sample IDs. `unavailable` maps each backend that cannot start to the reason it gave (a missing weight file, a missing package), so a client with no device to offer can say what to install; `python` and `packages` name the interpreter the routes were checked in and the MLX, PyTorch and vLLM versions it has. |
| POST /api/profile with {"selection": {...}} | Run on one catalog device ID using selected `samples`, `bits`, `modes` and `concurrency` arrays. Only checked combinations are measured. |
| POST /api/profile with {} for four songs or {"full":true} for the configuration matrix | HTTP 202 with the report ID and a boolean indicating whether this request created the run |
| GET /api/profile | Latest report, or JSON null before the first run |
| GET /api/profile?id=ID | A specific report, including its per-song timings. Add compact=1 for progress polling and compare=ID for changes in realtime factor, stage tok/s and memory peaks against a saved report |
| GET /api/profile/history | IDs, dates, versions and terminal states, newest first |
| GET /api/profile?id=reference | Bundled M5 Max measurements for seven configurations and the ten reference songs each |
| GET /api/profile/report.md?id=ID | Download a Markdown report with per-configuration and per-song results. Accepts `reference` and local report IDs |
| POST /api/profile/stop with the report ID in the id field | Stops the matching run at a safe point and keeps its measurements |
| POST /api/model/wake with an empty JSON object | Starts normal model warmup when readiness is cold |

Sample counts distinguish actual attempts from resolved work, which includes unsupported or skipped cells. Each default configuration uses four fixed songs on the selected backend. The archived reference uses ten. The report contains stage token counts, measured time intervals, aggregate rates, audio and memory figures, and the reason for any skip or failure. Missing measurements are null. Only successful complete rows qualify for recommendations or historical speed comparisons.

## Songs

`POST /api/sessions` starts a song and returns `{"id", "status", "options", "song", "batch"}`. A song waits when another is being generated. Fields (only `caption` is required):

| Field | Meaning |
| --- | --- |
| `caption` | Description: style, instruments, mood, voice, tempo |
| `lyrics` | Lyrics with section tags; empty for an instrumental |
| `duration`, `max_duration` | Seconds, at least 0.08. Values above 600 use 600. A shorter `max_duration` also caps `duration`. |
| `seed` | Integer; missing or negative draws one |
| `abc` | `true`: write a score before the music |
| `music` | `false`: score only |
| `score` | An ABC score to follow instead of writing one (a cover); sets `abc`, and its tempo, key and metre go into the plan |
| `bpm`, `keyscale`, `timesignature` | Replace the plan's values (`keyscale` like `B♭ major`, `timesignature` the beats per bar) |
| `streaming` | `false`: render the audio once at the end |
| `batch` | Number of songs, with seeds `seed`, `seed+1`, … |
| `concurrency` | 1–4: how many queued new songs may be generated at once (the language model decodes them together); default 1, one after another |
| `workspace` | Library workspace id |
| `sampler`, `steps`, `cfg_scale`, `redo`, `score_batch` | DiT and display settings; the defaults are the evaluated recipe |
| `sampling` | Per-stage language-model sampling, e.g. `{"music": {"temperature": 1.0, "top_k": 100}}` (stages `plan`, `abc`, `music`); defaults in `/api/info` |

| Request | Reply |
| --- | --- |
| `GET /api/sessions/{id}` | `{"id", "status", "options", "song": {"title", "rating", "workspace", "cover"}}` |
| `GET /api/sessions/{id}/flac`, `/mp3`, `/wav` | The audio file: loudness-matched to −16 LUFS, 48 kHz stereo |
| `GET /api/sessions/{id}/pcm?start=S&end=E` | Raw samples S to E (at most 32 s), float32 little-endian, stereo interleaved |
| `POST /api/sessions/{id}/pause`, `/stop`, `/resume` `{}` | The song's new state |
| `POST /api/sessions/{id}/retake` `{"seconds": S, "seed": N}` | A new song that keeps the first S seconds |
| `POST /api/sessions/{id}/retake` `{"abc_prefix": TEXT, "seed": N}` | A new song that keeps the given opening bars of the score |
| `POST /api/sessions/{id}/song` `{"title", "rating", "workspace"}` | Changes the library entry; `caption` and `lyrics` for uploaded songs |
| `GET`/`POST /api/sessions/{id}/cover` | The cover image; POST the image bytes to replace it |

A song's `status` is `created`, `queued`, `running`, `pausing`, `paused`, `stopped`, `complete` or `failed`.

## Following a song

`GET /api/sessions/{id}/events?since=N` returns `{"events": [...], "status"}`, at most 256 events from number N. Poll with the count you have. Each event has `event`, `seq` and `elapsed` (seconds since the song started) and:

| `event` | Fields |
| --- | --- |
| `status` | `status` |
| `metadata` | `metadata`: the plan (`bpm`, `keyscale`, `timesignature`, `duration`, `caption`, `language`) |
| `abc`, `abc_final` | `text`: the score so far, or the finished score |
| `lm_progress` | `stage` (`plan`, `abc`, `music`), `tokens`, `seconds`: cumulative newly generated output IDs and wall time in the current sampling pass; emitted at its start, at most twice per second while tokens arrive, and on pause |
| `stage_end` | `stage` (`plan`, `abc`, `music`), `reason`, `seconds`, `tokens`: completed sampling pass; supplied scores and old records may omit `tokens` |
| `audio` | `start`, `end`: new samples at 48 kHz now available |
| `dit`, `decoder` | A completed DiT or audio decoder window: `start`, `end` in frames (25 per second), `seconds` for that window; decoder time includes its first-piece pass |
| `first_pcm` | `elapsed`: when the first new audio became available |
| `warning`, `error` | `message` |

Events carry `elapsed`, the engine time used by the web and CLI timelines. Timing and token
fields are observations; they do not affect sampling or task state. Progress token counts
replace the previous count for that pass; do not sum successive `lm_progress` packets.
For a stage's overall rate, sum tokens and seconds from its completed passes, adding only the
latest snapshot of any active pass. Retained prefixes on resume are excluded from new counts.

## Library

| Request | Reply |
| --- | --- |
| `GET /api/sessions?q=&offset=&workspace=&playlist=&sort=newest` | `{"sessions": [20 rows], "more"}` with `id`, `title`, `caption`, `status`, `seconds`, `updated`, `seed`, `rating`, `workspace`. A queued song left outside the queue after restart also has `"orphaned": true`. |
| `POST /api/library/upload` (body: the audio file; headers `X-Filename`, `X-Workspace`, URL-encoded) | A new song with only audio; title, description and lyrics come from the file's tags |
| `GET /api/library` | Workspaces and playlists |
| `POST /api/library` `{"action": …}` | `create_workspace` / `create_playlist` `{name}`, `rename_…` `{id, name}`, `delete_…` `{id}`, `add_song` / `remove_song` `{id, song}` |
| `POST /api/library` `{"action":"delete_song","id":…}` | Permanently deletes the song, its library files and all playlist entries. Wait until generation has finished or paused. An orphaned song can be deleted by ID even if its details cannot be opened. |
| `GET /examples.json` | The 200 example prompts: `id`, `language`, `family`, `style`, `caption`, `lyrics` |
| `GET /api/prompts` | `{"prompts": [...]}`: saved prompts, newest first; each has `id` (`m…`), `name`, `caption`, `lyrics`, `language`, `style`, `created` |
| `POST /api/prompts` `{"action": …}` | `save` `{caption, lyrics, name, language, style}` (the same description and lyrics return the prompt already saved), `update` `{id, …fields}`, `delete` `{id}` |

## Covers

| Request | Reply |
| --- | --- |
| `POST /api/sessions/{id}/score` `{}` | `{"abc", "source", "seconds"}`: the song's own score (`source: "song"`), or SheetSage2's (`"sheetsage2"`, kept with the song). 409 `{"install": true}` when SheetSage2 is not installed |
| `GET /api/cover` | SheetSage2: `ready`, `folder`, `device`, `error` |
| `POST /api/cover/setup` `{"folder": DIR}` | Checks a SheetSage2 folder (`SheetSage2/`, `MERT-v2-FullSong/`, `.venv/`) and saves it when it works |

A cover is `POST /api/sessions` with the score of another song as `score`, and that song's length as `duration`.
