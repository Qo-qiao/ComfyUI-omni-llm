# CLI workflows and output contracts

Use explicit `-o` and `--json` for agent workflows, keep the returned song ID, and direct diagnostics to stderr. The commands below describe existing behavior.

## Generate and inspect

```sh
acemusic run "Acoustic folk, soft female vocal, 96 BPM" \
  --lyrics-file lyrics.txt --duration 120 --abc --seed 42 \
  -o folk.flac --json > result.json

# Replace SONG_ID with result.json's id; titles can be ambiguous.
acemusic show SONG_ID --json
acemusic show SONG_ID --lyrics
acemusic score SONG_ID -o folk.abc --json
acemusic export SONG_ID -o folk.mp3 --json
```

`run`, `resume` and `retake` return the finished song's metadata, including `id`, `title`, `seconds`, `file`, `format`, `plan` and `seed`. Use the actual `seconds`, since the model can end before the requested duration. An eight-character ID prefix works when unique. Do not present a saved path as a completed song until the command succeeds.

| Output mode | stdout | stderr |
| --- | --- | --- |
| `run ... -o song.flac --json` | One JSON result | Progress or error |
| `run ... -o song.flac --json --quiet` | One JSON result | Errors; no progress |
| `export ID --format flac > song.flac` | Binary audio | Diagnostics |
| `show ID --lyrics` / `--score` | Text | Diagnostics |

Avoid mixing binary stdout and JSON in the same command. Save audio with `-o` when consuming JSON. `serve` is a long-running foreground process and has no `--json` result contract.

## Interactive progress and listening

On an interactive terminal, `run`, `resume` and `retake` display the plan as labeled fields:
the full caption (wrapped to the terminal width), tempo, key, meter, duration and language.
Once the plan is available, a progress bar shows generated audio seconds divided by planned
seconds, for example `41.0 / 149.0 s 28%`. It advances when new audio arrives. Before the plan,
the CLI shows its waiting or planning stage. Elapsed waiting time stays visible throughout.
A song can finish before its planned duration; the bar retains the actual ratio.
The full plan is also available through `acemusic show SONG_ID --json`.

The live panel also shows measurements from the executor:

- Plan, Score and Music: measured stage time, newly generated tokens and average tok/s.
  Counts include accepted output IDs and exclude prompt tokens, retained prefixes and draft
  proposals. Time includes prefill and any wait inside that sampling pass; it is a per-song
  wall-time rate, including when songs share a concurrent batch.
- DiT and Decoder: total measured time, average seconds per completed window and window count.
  The decoder's first-piece time is already included in its first window. Partial windows
  currently executing are included once their completion event arrives.
- Colored time bars use the same `elapsed - seconds` to `elapsed` intervals as the web page.
  Plan/Score/Music are separate rows on one engine time axis. The first-audio timestamp comes
  from `first_pcm`; CLI elapsed time measures this command's wait and can differ on resume.

Older running workers and saved songs may lack token counts; the panel displays `tok/s --`
for those records. Restart the service with the updated code when it is idle to get token
measurements for new runs. No model or sampling settings change with this display update.

With `--abc`, the Score timing row reports generation time and token rate.
The terminal does not display notation, a score preview or a web link.
Saving audio also saves its existing score as a same-named `.abc` file by default.
The final result lists the audio and score paths once. Use `acemusic score SONG_ID -o song.abc`
to save it separately. A supplied cover score is labeled `provided score`,
without a fabricated generation rate.

`NO_COLOR=1` disables colors while keeping live progress. `--quiet` hides progress. `--json`,
redirected output and `TERM=dumb` keep plain diagnostics without terminal control sequences.

Generation streams by default; `--whole-song` renders the audio once at the end. The CLI waits
for completion before downloading `-o song.flac` or writing audio to stdout. Opening that path
early or piping the command into a player does not provide live playback. To listen during
generation, open the song in the service's web page (normally `http://127.0.0.1:23765`) and press
play once audio is available. The web player fetches successive PCM segments as they arrive.
The CLI currently has no playback command or `--play` option.

## Score exports

```sh
# Default: song.flac and song.abc
acemusic run "acoustic guitar" --abc -o song.flac --json

# Select another score format or path
acemusic run "acoustic guitar" --abc -o song.flac --score-format midi --json
acemusic run "acoustic guitar" --abc -o song.flac --score-output scores/song.musicxml --json

# Convert a saved score without generating the song again
acemusic score SONG_ID -o song.mid --json
acemusic score SONG_ID -o song.musicxml --json
```

`run`, `resume`, `retake` and `export` save an existing score next to the audio.
The default is ABC; `--score-output` infers `.abc`, `.mid`/`.midi` or `.xml`/`.musicxml`.
`--score-format abc|midi|musicxml` overrides that inference. These options only affect export;
`run --abc`, `--score FILE` or a cover enables the score-generation path as before.
Audio export never starts transcription. `acemusic score` keeps its existing behavior of
transcribing when no score is saved, which requires SheetSage2.

The result retains `file` and `format` for audio and adds `score_file` and `score_format`
when a score is saved. Plain output labels both paths as `Audio` and `Score`.
No score means no automatic sidecar. Explicitly requesting a score export for a scoreless
song reports an error. Audio already downloaded remains available if score conversion fails.

When audio goes to stdout, no automatic score filename is chosen; use `--score-output FILE`.
This keeps binary audio clean for pipes. `acemusic score ID` still prints ABC text by default;
`-o FILE` saves it and reports the absolute path (`file`, `format` with `--json`).
`score --format midi|musicxml` without `-o` saves `SHORT_ID.mid` or `SHORT_ID.musicxml`.
Use `score -o - --format midi` for binary score stdout, without `--json`.

ABC export needs no extra tools. Other formats use optional command-line converters:

| Format | Converter | Setup |
| --- | --- | --- |
| MIDI | [abc2midi (abcMIDI)](https://github.com/sshlien/abcmidi) | macOS: `brew install abcmidi`; Debian/Ubuntu/WSL: `sudo apt install abcmidi`; Windows: upstream executable |
| MusicXML | [abc2xml](https://github.com/willem179/abc2xml) | Download upstream `abc2xml.py`; set `ACEMUSIC_ABC2XML` to its absolute path. Version 118 uses only Python's standard library. |

The CLI checks `ACEMUSIC_ABC2MIDI` / `ACEMUSIC_ABC2XML`, then tools beside the installed
executable, then `abc2midi` / `abc2xml` on PATH. A `.py` converter uses the same Python
discovery as the model launcher, including `ACEMUSIC_PYTHON`; it does not start any models.
On PowerShell use `$env:ACEMUSIC_ABC2XML = 'C:\\tools\\abc2xml.py'`.
The CLI does not download or install converters automatically. No JavaScript runtime,
browser or music21 dependency is added. The original ABC remains in the song library;
MIDI contains playback events, while ABC and MusicXML retain written notation.
External `abc-include` files are not expanded during export.

## Pause, resume and retake

From another terminal, find the ID with `acemusic ps --json`, then:

```sh
acemusic pause SONG_ID --json
acemusic resume SONG_ID -o continued.flac --json
acemusic retake SONG_ID --at 30 --seed 43 -o variation.flac --json
```

`run` stays attached to the generation until it finishes. `pause` and `stop` are controls
for another terminal or script; they never start a missing service. Both leave the models
loaded. To close the service itself and release its models, use `acemusic service stop --json`;
see [Service guide](service.md) for waiting, exit behavior and older versions.

Pausing ends the waiting `run` with exit 1 and a continuation hint. `resume` continues that song; `retake` creates a new song while preserving the original's raw audio before the cut. The service rounds the requested cut down to an even music-token frame (80 ms): `--at 5` cuts at 4.96 s; the `fork` event records the actual cut. Whole-track export gain may change, so exported prefixes need not be byte-identical. `stop ID` keeps what has been generated; `export ID` can save that partial audio.

For concurrent work, submit separate `run` requests with matching `--concurrency 2` (up to 4) and sampling settings. The scheduler can group compatible queued new songs on MLX and on the vLLM language model. This flag permits grouping; it does not create multiple songs. Use IDs for pause/stop so another request is not affected. Resume/retake and staged-mode restrictions are implementation-dependent; do not infer that every backend batches from this option's presence.

## Cover an upload or follow an ABC score

```sh
acemusic sheetsage2 --json
acemusic upload original.flac --json
acemusic edit UPLOAD_ID --lyrics-file lyrics.txt --description "Original folk song" --json
acemusic score UPLOAD_ID -o original.abc --json
acemusic run "Jazz trio, brushed drums, gentle vocal" \
  --cover UPLOAD_ID -o cover.flac --json
```

Transcription requires the separate SheetSage2 installation; an existing song with a saved score can reuse it. A cover inherits the source duration and, if not supplied, lyrics. You can also use `--cover original.flac` to upload and cover in one request, or `--score original.abc --duration 120` to follow an existing score. Transcription mistakes can affect the cover; report that a score was produced separately from any assessment of musical quality.

## Save reusable prompts

```sh
acemusic prompt save "Warm jazz piano" --name "Evening piano" \
  --language instrumental --style jazz --json
acemusic examples --mine --json
acemusic run --example SAVED_PROMPT_ID -o evening.flac --json
acemusic prompt rm SAVED_PROMPT_ID --json
```

Built-in examples use numeric IDs such as `042`; saved prompts use IDs beginning with `m`. Deleting a saved prompt does not delete generated songs.

## Exit status and recovery

| Code | Meaning | Handling |
| --- | --- | --- |
| 0 | Requested client operation succeeded | Read its JSON/text/audio result |
| 1 | Operational failure, or a waiting generation was paused/stopped | Read stderr and saved song state; resume/export if appropriate |
| 2 | Invalid CLI arguments | Correct arguments before retrying |
| 130 | Interrupted client | During `run`, its own song is stopped and the service stays resident. During `resume`/`retake`, only the waiting client exits. During `service stop`, the accepted shutdown continues. During `service start`, the background service continues loading/running. |

Progress is not a result, and a failed command need not produce JSON. When reporting verification, separate command success, saved audio integrity, model numerical agreement and listening assessment. The [service guide](service.md) covers startup failures and memory management; the [HTTP API](http-api.md) gives event and state fields.
