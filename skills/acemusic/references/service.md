# Models and the resident service

Use this guide when choosing weights, changing precision or backend, starting or stopping the service, or diagnosing startup. The native executable runs a Rust service for HTTP, queue, task state, library and process supervision. Python keeps model execution, hyperparameters and computation checkpoints. Install the native executable separately; the Python package contains inference code and has no Rust build dependency. Apple silicon defaults to MLX; inference backends remain unchanged.

## Start with a specific model set

For a native installation, run `acemusic setup` to prepare its Python environment. Source developers can activate their inference environment or select its Python explicitly. Installing the agent skill alone does not install the executable, dependencies or weights.

The installed `acemusic` executable provides the Rust service. Set `ACEMUSIC_PYTHON` to the existing inference environment's interpreter when starting a service. Otherwise a verified uv-managed runtime takes precedence over shell environments. Earlier wheel installations and source checkouts keep their interpreter discovery; a standalone installation automatically prepares its managed environment before starting a local service. Setup reuses uv 0.13.12 or newer when available, otherwise installs a private copy, then installs managed Python 3.13 and the dependencies in `uv.lock`. The selected interpreter must import `acemusic`. Setup never loads models. See [desktop and environment setup](../../../docs/desktop.md) for directories, supported platforms and troubleshooting.

```sh
acemusic service start --models /path/to/models --out /path/to/songs --backend mlx --bits 4
```

This starts the service in the background and returns after models are ready.
Continue in the same terminal:

```sh
acemusic ps --json
acemusic run "Warm instrumental piano" --duration 30 -o piano.flac --json
```

`ps` is read-only and does not start the service. Commands such as `run`, `list` and `show` call the service and can start it when it is absent, even if the particular request only reads the library. A manually started service supplies the models for all its clients; `run` has no model-selection flags.

| Directory under `--models` | Contents |
| --- | --- |
| `lm/` | Language model, tokenizer, `loop/config.json` and `loop/weights.safetensors` |
| `drafter/` | Compatible DSpark draft-model weights and config |
| `dit/` | DiT weights, config and text tokenizer |
| `decoder/` | Audio decoder weights and config |
| `gguf/` | Converted models for the C++ backend only |

Choose compatible component directories independently with MLX or PyTorch/vLLM:

```sh
acemusic service start \
  --models /path/to/models \
  --target /path/to/lm \
  --drafter /path/to/drafter \
  --dit /path/to/dit \
  --decoder /path/to/decoder \
  --backend mlx --bits 8
```

These paths must contain weights compatible with this project's looped language model, token vocabulary and audio pipeline. An arbitrary language-model checkpoint will not work. There is no model-name registry; [`acemusic download`](#downloading-the-models) fetches the published weights.

## Backend and precision

| Selection | What it controls | Important limit |
| --- | --- | --- |
| `--backend mlx` | MLX DiT and decoder; LM defaults to MLX | Apple silicon; uses DSpark when its weights are available |
| `--backend pytorch --lm-backend vllm` | PyTorch audio and vLLM language model | Install dependencies for the actual GPU/platform; opt in using `acemusic setup --with-drafter` or pass `--drafter PATH` |
| `--backend pytorch --audio-device mps --lm-backend mlx` | PyTorch audio on Mac, MLX language model | Both frameworks use the same machine's memory |
| `--backend pytorch --lm-backend transformers` | PyTorch audio and the language model in stock Transformers | Portable baseline on any device Transformers supports (`--lm-device cuda`, `mps` or `cpu`); BF16 only, no draft model, one request at a time |
| `--lm-backend nanovllm` | PyTorch audio and the hand-written Qwen3.5 backbone with a captured decode graph | AMD GPUs under ROCm, where it is the fastest option: 1.2x llama.cpp at the same weight width and 2x the portable baseline; one sequence, no draft model; `--bits` chooses the packed width, `--lm-device` and the `ACEMUSIC_NANOVLLM_*` switches apply |
| `--backend cpp` | C++ LM, DiT and decoder | Install the matching [C++ package](../../../acemusic/backend/README.md#run-the-c-backend) and prepare GGUF weights first |
| `--backend pytorch --lm-backend cpp` | PyTorch DiT and decoder, `acemusic-lm` for the music tokens | Install `acemusic-lm` and convert the GGUF files (4-bit `lm-Q4_K_M.gguf` by default, plus `drafter.gguf` for speculation); the audio side keeps the released PyTorch weights, so both sets are needed |
| `--bits 4`, `8`, `16` | MLX language-model and drafter precision | Default 4; does not quantize the DiT or decoder. A language model already quantized by MLX (`src/tools/quantize_lm_mlx.py`) loads at the width it was written with, and another `--bits` is refused |
| `--bits 4`, `8`, `16` with C++ | `lm-Q4_K_M.gguf`, `lm-Q8_0.gguf`, `lm.gguf` | Default 4; falls back to the smallest converted file installed, since the language model shares the card with the audio models |
| `--bits` with vLLM | Unset or 16 accepted | Quantized vLLM checkpoints are selected with `--target`; `--bits 4` is rejected |
| `--bits` with the Transformers baseline | Unset or 16 accepted | The baseline runs the BF16 checkpoint; quantization is an MLX option |
| `--bits` with the nanovllm runtime | 4, 8, 16 | Packs the linear layers for the decode step: default 4, the fastest and smallest, which moves the logits by cosine 0.992 against BF16; 8 moves them by 0.9998 and is a third slower; 16 keeps BF16 |
| `--draft-text N`, `--draft-music N` | Proposals per round from the draft model, for text (plan and score) and music tokens | 0 to 8; 0 disables proposals for that stage. With both values at 0, MLX and C++ skip loading the draft model. The defaults are the backend's own; measure yours |
| `--staged` | Finish and unload the LM before loading audio models | Reduces simultaneous model memory; audio starts after all tokens, and concurrency is disabled |

C++ loads inference weights from `MODELS/gguf/`. Its `--target`, `--dit` and `--decoder` overrides do not replace those GGUF paths; original directories also supply tokenizer/configuration metadata. For build instructions, measured results and platform coverage, see the repository's [backend guide](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/backend/README.md). Do not treat a supported argument as evidence that a device has been tested.

Advanced options include `--ar-python`, `--audio-python`, `--lm-device`, `--kv-cache-memory-bytes` and `--gpu-memory-utilization`. `acemusic service start --help` and the generated [command reference](cli.md#service-start) show all options. `ACEMUSIC_PYTHON` selects the model executor interpreter; `--ar-python` and `--audio-python` select its model-worker interpreters.

## Downloading the models

`acemusic download` fetches the folders this computer's configuration loads into the models folder and saves that folder as the one to use. It needs no Python environment.

```sh
acemusic download --dry-run            # what would be fetched, and how much is missing
acemusic download                      # into the saved models folder, or the default one
acemusic download --models /path/to/models --source modelscope --precision int4
```

| What is chosen | How |
| --- | --- |
| Folders | With an NVIDIA GPU: the language model at the precision of the launch configuration (`lm`, `lm-int8` or `lm-int4`; a precision the repository does not hold is replaced as the service replaces it), `dit` and `decoder`. On Apple silicon: the language model MLX quantized ahead of time, `lm-mlx-4bit` (`lm-mlx-8bit` with `--precision int8`; `lm` with `--precision bf16`, or when the repository holds no such folder), then `drafter`, `dit` and `decoder`. On an AMD GPU: `lm`, `dit` and `decoder` — the ROCm vLLM build reads `lm` on Linux, and the captured-graph runtime packs it to 4 bits itself on Windows. `--precision` asks for another language model. |
| Hub | `--source huggingface`, `modelscope`, or `auto` (the default): Hugging Face when it answers within five seconds, else ModelScope. `HF_ENDPOINT` and `MODELSCOPE_DOMAIN` name mirrors. |
| Repository | `ACE-Music/ACE-Music-V1-Flash` on Hugging Face and `ACEMusic/ACE-Music-V1-Flash` on ModelScope; `ACEMUSIC_MODEL_REPOSITORY` names another. |
| Token | `HF_TOKEN`, or the token a Hugging Face login saved; `MODELSCOPE_API_TOKEN`. A private repository refuses a request without one. |
| Folder | `--models`, else the saved models folder, else `$XDG_DATA_HOME/acemusic/models` (default `~/.local/share/acemusic/models`). |

A file is written as `NAME.part` and renamed once its size and, for the large files, its SHA-256 match what the hub lists. An interrupted download continues from what arrived when the command is run again; a file that is already there with the listed size is not fetched again. The command stops before downloading when the disk has less free space than is still needed. A connection that brings nothing for 45 seconds is left and opened again; after four attempts in a row without data the command stops with what arrived kept. Downloads go through the proxy named by `HTTPS_PROXY`, else, on Windows, the one set in the system's settings. `--json` prints `models`, `source`, `repository`, `folders`, `bytes`, `remaining_bytes` and `downloaded`.

## Launch configuration chosen for the GPU

On a computer with an NVIDIA GPU the service chooses its language-model precision, streamed or staged generation and the memory switches from the GPU's memory when it starts; on Apple silicon it chooses streamed or staged from the chip. `acemusic hardware` shows what was found and what is recommended, without starting anything (`--json` for the same as data); `GET /api/launch` on a running service adds what that launch applied. The first lines of the service log say the same.

| GPU memory | Language model | Generation | Switches | Known from |
| --- | --- | --- | --- | --- |
| 4 GB | INT4 | staged | low VRAM, vocabulary split, float16 decoder | estimate |
| 6 GB | INT4 | staged | the same | RTX 3080 with memory occupied |
| 8 GB | INT4; FP8 on RTX 40, MXFP8 on RTX 50 | streamed | the same | RTX 3080 with memory occupied (INT4) |
| 10 GB | INT8 | streamed | the same | RTX 3080 |
| 12 GB | INT8 | streamed | low VRAM, float16 decoder | estimate |
| 16 to 20 GB | INT8 | streamed | none | estimate |
| 24 GB and more | BF16 | streamed | none | estimate |

The precision is looked up in the models directory: `lm` (BF16), `lm-int8`, `lm-int4`, `lm-fp8`, `lm-mxfp8`. When the chosen one is not installed the nearest one that needs no more memory is loaded, then `lm`, and the log says so. FP8 and MXFP8 are chosen from the GPU's name; nothing yet checks that the installed vLLM runs them. Run `acemusic setup --with-drafter` to prepare the optional vLLM drafter. Use `--models DIR` to select an existing installation. If either the LM or drafter is missing, setup fetches the needed checkpoints through the model downloader. Use `acemusic download` for the audio models on a fresh machine. Once the Python environment and both source checkpoints are present, setup can prepare the cache offline. The next automatic service start uses it with the matching LM. An explicit `--drafter PATH` overrides the cache.

On Apple silicon only streamed or staged is chosen, from the chip's name. The width comes from `--bits` or the precision switch on the page. MLX loads `lm-mlx-4bit` or `lm-mlx-8bit` for that width when it is installed (written by `src/tools/quantize_lm_mlx.py`), and otherwise quantizes `lm` as it loads it; a `--target` is loaded as it is. The memory switches belong to the NVIDIA runtime.
| Chip | Generation | Known from |
| --- | --- | --- |
| M-series Max and Ultra | streamed | M5 Max (the bundled reference measurements); the others are estimates |
| Every other M-series chip | staged | M2; the others are estimates |

Streaming needs the DiT and the audio decoder to finish a window before the previous one has played, 20.48 s of new audio each time. On an M2, while the language model wrote, a 768-frame window took 41 to 68 s in the DiT and 18 to 33 s in the decoder, and the first audio was ready after 71 s. Staged, the language model writes the whole song alone and leaves before the audio models load. The staged configuration itself has not been timed on an M2 yet.

Each setting follows, in this order: a flag of this launch (`--precision bf16|int8|int4|fp8|mxfp8`, `--target`, `--staged`, `--kv-cache-memory-bytes`, `--gpu-memory-utilization`), an environment variable you set (`ACEMUSIC_LOW_VRAM`, `ACEMUSIC_SPLIT_VOCAB`, `ACEMUSIC_DECODER_HALF`, `ACEMUSIC_AUDIO_VRAM_GIB`; any value, `0` included, is kept), the saved manual choice, the recommendation. Nothing is chosen with `--commands`, for a backend other than the computer's usual one (MLX on Apple silicon; elsewhere vLLM with the PyTorch audio models, and not with `--bits`), or on a computer with neither an NVIDIA GPU, Apple silicon nor an AMD GPU. An AMD GPU on ROCm is launched as `--backend pytorch` with the language model the service pins for it: `--lm-backend vllm` on Linux, from the ROCm vLLM wheel, and `--lm-backend nanovllm` on Windows, where the released weights run in PyTorch packed to 4 bits as they load (no C++ build and no GGUF conversion). Either runtime still runs on the other platform. The DiT and decoder stay on the ROCm build of PyTorch. Prepare that environment by hand and point `ACEMUSIC_PYTHON` at it: `acemusic setup` installs the NVIDIA CUDA set and stops on an AMD card.

To keep choices of your own, add a `launch` object to `settings.json`:

```json
{"launch": {"mode": "manual", "precision": "int4", "staged": true, "split_vocab": false}}
```

`mode` is `auto` (the default), `manual` (the fields given replace the recommendation's; the others stay recommended) or `off` (the service starts as it did before, with its own defaults). The fields are `precision`, `staged`, `low_vram`, `split_vocab`, `decoder_half`, `audio_vram_gib`, `kv_cache_memory_bytes` and `gpu_memory_utilization`; on Apple silicon only `staged` is used. `ACEMUSIC_AUTO_CONFIG=0` turns the choice off for one launch. `ACEMUSIC_SIMULATE_VRAM_GIB=8` shows and applies the choice for a GPU of that size; it does not limit what the models allocate.

## Service address and lifecycle

Connections to `localhost`, `127.0.0.1` and `::1` bypass shell HTTP proxies automatically; no `NO_PROXY` setup is needed. Remote service connections still use the configured proxy.

The server binds to loopback. `--port` changes its port; `ACEMUSIC_HOST` tells clients where to connect. It does not expose the server on a network interface.

Without `--port` and `ACEMUSIC_HOST` the service takes port 23765, or the next free one up to 23784 when another program holds it, and writes its address to `service.json` beside `settings.json`. Clients read that file, so `acemusic run`, `acemusic ps` and the desktop app reach the service whichever port it became; `acemusic ps` prints the address. A named port is taken as given: when it is in use the start fails and says so, and a client that is answered there by another program reports that program's port instead of its reply. `GET /api/identity` answers `{"service": "acemusic", "version": ...}`; it is how a client tells this service from another program.

```sh
# Start in the background
acemusic service start --models /path/to/models --port 8776

# Use this address for subsequent commands in this shell
export ACEMUSIC_HOST=http://127.0.0.1:8776
acemusic ps --json
acemusic run "Instrumental jazz trio" -o jazz.flac --json
```

- Closing a client leaves the service and its loaded models resident. Ctrl-C during `run` stops that client's song and exits with 130.
- `acemusic stop ID` stops a song and keeps completed audio. It does not shut down the service or free all model memory.
- `pause` and `stop` control an existing service from another terminal or script; neither starts a missing service. `resume` can start the service again to continue a saved song.
- `acemusic service stop` shuts down the service selected by `ACEMUSIC_HOST` and releases its models. It works for foreground and automatically started background services. It sends the shutdown request directly, without waiting for model readiness, and waits until the service port refuses connections; shutdown never starts a missing service. `--json` returns `{"running":false,"host":"…"}` on success, including when the port already refuses connections. Network timeouts and address-resolution errors are reported as errors, never as successful shutdown. `--quiet` suppresses progress, keeping results and errors.
- The page stops the service too: **Settings**, then **Stop the service**. It sends the same shutdown request and then shows that the service has stopped. The desktop client has **Stop service and quit** in its tray menu instead.
- After shutdown is accepted, the CLI polls for up to about 45 seconds. If the service keeps answering, the command exits with 1 and reports a timeout. Ctrl-C while waiting exits with 130; it does not cancel the shutdown request. The executor's existing cleanup waits up to 30 seconds before terminating remaining owned processes.
- Ctrl-C in the `serve` terminal closes the foreground service. The restricted `--upstream-port` web proxy does not forward shutdown.
- To change startup models/backend, finish or stop active songs, shut down that service, then start it with the new arguments. Starting another server on the same port does not reconfigure the old one.
- Multiple ports mean separate services and potentially duplicate model memory. Prefer one service when changing a setting on one Mac.
- A non-local `ACEMUSIC_HOST` is contacted without automatically starting a remote service. Access to a remote loopback service normally uses a tunnel; setting this variable alone does not configure one.

The web/API can reload MLX LM precision and save model/audio directories. These are separate operations from starting `serve`; see [HTTP API](http-api.md#service). Explicit startup component overrides remain relevant after a settings restart.

## Settings and files

Directory precedence is explicit `service start` / `serve` arguments, saved settings, then defaults. Startup flags apply to that invocation; they are not automatically saved as future defaults. Precision and backend flags are also not stored in `settings.json`.

| File or location | Purpose |
| --- | --- |
| `$XDG_CONFIG_HOME/acemusic/settings.json` | Saved model, audio and SheetSage2 locations; `XDG_CONFIG_HOME` defaults to `~/.config` |
| `$XDG_CONFIG_HOME/acemusic/service.log` | Automatically started service's stdout/stderr |
| `AUDIO_DIR/logs/` | Worker diagnostics, including LM/audio load failures |
| `AUDIO_DIR/versions/ID/session.json`, `song.json`, `events.jsonl` | Rust-owned task metadata, song fields and ordered events |
| `AUDIO_DIR/versions/library.json`, `prompts.json` | Original library and prompt file formats |
| `AUDIO_DIR/versions/` | Raw audio, model computation checkpoints and media; old files remain readable |
| `AUDIO_DIR/service.lock`, `engine.lock` | Prevent two services or model executors from owning one output directory |
| Checkout `models/`, `outputs/` | Defaults when running the source checkout |
| `$XDG_DATA_HOME/acemusic/models/`, `outputs/` | Package-install defaults; `XDG_DATA_HOME` defaults to `~/.local/share` |

## Diagnose a failure

| Observation | Check or next action |
| --- | --- |
| `acemusic` not found | Install the native program or build `target/release/acemusic`; Python/skill installation alone does not supply it |
| `ps` reports `running: false` | No service answered; this can be normal before the first request |
| `readiness: warming` | Wait for that service; inspect its log if loading stops progressing |
| Service exited before starting | Read `service.log`; check dependency imports, model paths and whether the port is occupied |
| `readiness: failed` | Read service and worker logs before retrying; record the underlying error |
| Worker was killed / memory exhausted | Check other resident services; stop unneeded owned services, reduce LM precision, or consider staged mode |
| Different result with the same seed | Record model weights, backend, precision, sampling and concurrency; a seed alone does not guarantee identical audio |
| SheetSage2 unavailable | `acemusic sheetsage2` checks setup; transcription has its own environment and memory needs |

Do not repeatedly restart models after the same failure. Preserve the error and fix the identified cause first.

## Recovery and compatibility

The service reads original `state.npz` headers in pages and adds `session.json` metadata beside them. Existing `song.json`, `events.jsonl`, audio and model files are preserved. It continues using `library.json` and `prompts.json`. New model snapshots are `compute-ATTEMPT.npz`; versions before the `acemusic` program cannot open songs this service has continued, so keep a copy of the songs folder if you may go back.

Restart does not resubmit old queued jobs. History reads the saved status; first access restores a saved running session as paused, following the original Session.restore rule. Missing computation files and audio-length mismatches produce errors; the service does not truncate audio to hide a mismatch. Resume uses the last valid computation snapshot.

During operation, a disconnected model executor makes the service unavailable and marks its active jobs failed; restart is manual. Normal service shutdown requests a pause, waits up to 30 seconds and then cleans up the owned process tree. Unix uses a dedicated process group, Windows uses a Job Object; unrelated services are not targeted. A directory lock prevents simultaneous ownership of a song library.

## Background and foreground operation

`acemusic service start` always launches in the background. It displays loading
progress on stderr, waits for `readiness: "ready"`, then returns the terminal.
An interactive terminal shows a live model tree with one model-root path, separate
load/warmup times, and a final startup total. Device model, OS/architecture, GPU
inventory and total/available GPU memory appear above the tree. Memory is sampled
at startup. Apple Silicon is labeled `Unified memory`; its available value is an
estimate from free, inactive and speculative OS pages, not a Metal allocation
guarantee. Missing device information is `Unavailable`.

Warmup time is accumulated inside each worker's private startup requests, excluding
model load and coordinator waiting. It includes request computation and file I/O.
LM and DSpark run speculative inference together, so the drafter is labeled `shared
with LM`. DiT includes text conditioning and denoising; decoder includes all warmup
decode calls. Concurrent work means these times need not add up to wall time.
Native loaders that load components together explicitly report a combined duration.
Detailed loader paths and events remain in `service.log`.

Redirected output gets one plain final tree. `NO_COLOR` disables color; `TERM=dumb`
disables cursor updates. `--quiet` hides progress; `--json` keeps progress on stderr.

`--json` returns `{"running":true,"readiness":"ready","host":"…"}`. An existing
service is reused; an existing warmup is awaited. Explicit model/directory options
must match the running configuration. A mismatch or an option an older service
cannot confirm is an error: stop the service, then start with the desired options.
Options apply to this launch and are not saved as defaults.

`--port` selects a local loopback service for this start command. Later commands
must use the corresponding `ACEMUSIC_HOST`; for example, after starting on 8776,
use `ACEMUSIC_HOST=http://127.0.0.1:8776 acemusic service stop`. Without `--port`,
the usual host environment variable and default port apply. A client cannot start
a missing service on another machine.

Ctrl-C while waiting for `service start` exits the client with 130; the detached
service continues loading/running. To cancel that service too, use `service stop`.
Concurrent local starts share a launch lock and reuse the same service.

`acemusic serve` remains the foreground entry point: it holds the terminal and
writes logs there; Ctrl-C closes the service and its model processes. Its proxy
option `--upstream-port` is exclusive to this foreground entry point. Both modes
use the same service implementation and can be closed by `service stop`.
