# acemusic CLI reference

Generated from the compiled Rust CLI. `serve` runs the native Rust HTTP service,
queue, job state and library. Model execution and hyperparameters remain in Python.
Install the native program separately from the Python package. `acemusic setup` prepares
the shared inference environment with uv, without loading models. Optional MusicXML export uses a converter.

`ACEMUSIC_PYTHON` explicitly selects a developer environment. Otherwise a prepared managed runtime
takes precedence over shell environments. Existing wheel/source environments remain supported;
a standalone native install prepares its runtime on first local service start. An already running
service needs no local Python client.

See [Service guide](service.md) and [Workflows](workflows.md) for shared behavior.

```text
ACE Music V1 Flash: songs on this computer

Usage: acemusic [COMMAND]

Commands:
  setup       Prepare the shared Python environment with uv; does not start models
  hardware    Show this computer's GPU and the launch configuration chosen for it
  update      Check whether a newer release of ACE Music is published
  download    Download the model files this computer's configuration loads
  serve       Run the resident service in the foreground
  service     Start or stop the resident model service
  run         Make a song and save its audio
  profile     Benchmark four fixed songs on the selected backend
  examples    List built-in or saved example prompts
  prompt      Save or delete a reusable prompt
  list        List the song library
  show        Show song details, lyrics and score
  score       Read, transcribe or export a song's score
  ps          Show model and task status without starting models
  pause       Pause a generation from another terminal or script; keep models loaded
  stop        Stop a song; keep models loaded (use service stop to exit the service)
  resume      Resume a paused song
  retake      Keep a prefix and regenerate the rest
  export      Save a song's audio
  upload      Add an audio file to the library
  edit        Change song title or uploaded lyrics/description
  sheetsage2  Check or configure SheetSage2

Options:
  -V, --version  
  -h, --help     Print help

ACEMUSIC_HOST selects the service. ps only checks status. Built-in examples work offline.
```

## setup

```text
Prepare the shared Python environment with uv; does not start models

Usage: acemusic setup [OPTIONS]

Options:
      --json                   Print one JSON result
  -q, --quiet                  Suppress progress on stderr
      --models <models>        Folder to download into; defaults to the saved models folder
      --source <source>        Where to download from; auto takes Hugging Face when it answers, else ModelScope [default: auto] [possible values: auto, huggingface, modelscope]
      --precision <precision>  Language model precision instead of the choice for this GPU [possible values: bf16, int8, int4, fp8, mxfp8]
      --with-drafter           Enable DSpark for the selected LM; prepare the vLLM music drafter locally
  -h, --help                   Print help
```

## hardware

```text
Show this computer's GPU and the launch configuration chosen for it

Usage: acemusic hardware [OPTIONS]

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## update

```text
Check whether a newer release of ACE Music is published

Usage: acemusic update [OPTIONS]

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## download

```text
Download the model files this computer's configuration loads

Usage: acemusic download [OPTIONS]

Options:
      --json                   Print one JSON result
  -q, --quiet                  Suppress progress on stderr
      --models <models>        Folder to download into; defaults to the saved models folder
      --source <source>        Where to download from; auto takes Hugging Face when it answers, else ModelScope [default: auto] [possible values: auto, huggingface, modelscope]
      --precision <precision>  Language model precision instead of the choice for this GPU [possible values: bf16, int8, int4, fp8, mxfp8]
      --dry-run                Show what would be downloaded and stop
  -h, --help                   Print help
```

## serve

```text
Run the resident service in the foreground

Usage: acemusic serve [OPTIONS]

Options:
      --port <port>
          Listen port; defaults to ACEMUSIC_HOST's, else the first free one from 23765
      --backend <backend>
          Audio backend; cpp renders audio in C++ [possible values: mlx, pytorch, cpp]
      --lm-backend <lm-backend>
          Language model runtime; vLLM where installed, else the captured-graph runtime on an AMD GPU [possible values: mlx, vllm, transformers, cpp, nanovllm]
      --loop-depth <loop-depth>
          Recurrent-block passes per token: 1, 2 (default), or 3
      --bits <bits>
          LM precision: MLX, C++ and the captured-graph runtime default to 4; the captured-graph runtime follows a compressed-tensors checkpoint instead, when the model directory holds one; vLLM loads the compressed-tensors checkpoint of that width (--target, or MODELS/lm-int4 / lm-int8) [possible values: 4, 8, 16]
      --draft-text <draft-text>
          Draft proposals per round for text tokens; 0 disables drafting
      --draft-music <draft-music>
          Draft proposals per round for music tokens; 0 disables drafting
      --precision <precision>
          vLLM language model precision; defaults to the choice for this GPU [possible values: bf16, int8, int4, fp8, mxfp8]
      --staged
          Unload LM before audio inference; disables streaming overlap
      --fixed-window
          Use fixed 768-frame audio workers (already enabled)
      --models <models>
          Directory containing lm/, drafter/, dit/ and decoder/
      --target <target>
          Language model directory override
      --drafter <drafter>
          Compatible DSpark draft model directory
      --dit <dit>
          DiT model directory override
      --decoder <decoder>
          Audio decoder directory override
      --out <out>
          Audio and song-library directory
      --audio-device <audio-device>
          PyTorch device, e.g. cuda, mps or cpu
      --lm-device <lm-device>
          Transformers baseline device; defaults to cuda, mps, then cpu
      --ar-python <ar-python>
          Python interpreter for the LM worker
      --audio-python <audio-python>
          Python interpreter for audio workers
      --commands <commands>
          JSON file with custom worker commands
      --kv-cache-memory-bytes <kv-cache-memory-bytes>
          vLLM KV cache budget (default: sized to the GPU)
      --gpu-memory-utilization <gpu-memory-utilization>
          vLLM startup free-memory share
      --upstream-port <upstream-port>
          Proxy an existing loopback tunnel
  -h, --help
          Print help

Native Rust HTTP service, queue and library. Set ACEMUSIC_PYTHON to the existing model environment. Inference and hyperparameters remain in Python.
```

## service

```text
Start or stop the resident model service

Usage: acemusic service <COMMAND>

Commands:
  start  Start in the background and wait for models to be ready
  stop   Stop the service and release model memory

Options:
  -h, --help  Print help
```

## service start

```text
Start in the background and wait for models to be ready

Usage: acemusic service start [OPTIONS]

Options:
      --json
          Print one JSON result
  -q, --quiet
          Suppress progress on stderr
      --port <port>
          Listen port; defaults to ACEMUSIC_HOST's, else the first free one from 23765
      --backend <backend>
          Audio backend; cpp renders audio in C++ [possible values: mlx, pytorch, cpp]
      --lm-backend <lm-backend>
          Language model runtime; vLLM where installed, else the captured-graph runtime on an AMD GPU [possible values: mlx, vllm, transformers, cpp, nanovllm]
      --loop-depth <loop-depth>
          Recurrent-block passes per token: 1, 2 (default), or 3
      --bits <bits>
          LM precision: MLX, C++ and the captured-graph runtime default to 4; the captured-graph runtime follows a compressed-tensors checkpoint instead, when the model directory holds one; vLLM loads the compressed-tensors checkpoint of that width (--target, or MODELS/lm-int4 / lm-int8) [possible values: 4, 8, 16]
      --draft-text <draft-text>
          Draft proposals per round for text tokens; 0 disables drafting
      --draft-music <draft-music>
          Draft proposals per round for music tokens; 0 disables drafting
      --precision <precision>
          vLLM language model precision; defaults to the choice for this GPU [possible values: bf16, int8, int4, fp8, mxfp8]
      --staged
          Unload LM before audio inference; disables streaming overlap
      --fixed-window
          Use fixed 768-frame audio workers (already enabled)
      --models <models>
          Directory containing lm/, drafter/, dit/ and decoder/
      --target <target>
          Language model directory override
      --drafter <drafter>
          Compatible DSpark draft model directory
      --dit <dit>
          DiT model directory override
      --decoder <decoder>
          Audio decoder directory override
      --out <out>
          Audio and song-library directory
      --audio-device <audio-device>
          PyTorch device, e.g. cuda, mps or cpu
      --lm-device <lm-device>
          Transformers baseline device; defaults to cuda, mps, then cpu
      --ar-python <ar-python>
          Python interpreter for the LM worker
      --audio-python <audio-python>
          Python interpreter for audio workers
      --commands <commands>
          JSON file with custom worker commands
      --kv-cache-memory-bytes <kv-cache-memory-bytes>
          vLLM KV cache budget (default: sized to the GPU)
      --gpu-memory-utilization <gpu-memory-utilization>
          vLLM startup free-memory share
  -h, --help
          Print help

Always starts a detached background service; this client waits for model readiness. Ctrl-C only ends the wait. Use `acemusic serve` for foreground logs and Ctrl-C shutdown. Use `acemusic service stop` to close either mode. Startup flags apply to this launch, not future defaults.
```

## service stop

```text
Stop the service and release model memory

Usage: acemusic service stop [OPTIONS]

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## run

```text
Make a song and save its audio

Usage: acemusic run [OPTIONS] [description]

Arguments:
  [description]  Style, instruments, mood, voice and tempo

Options:
      --json                         Print one JSON result
  -q, --quiet                        Suppress progress on stderr
      --lyrics <lyrics>              Lyrics text
      --lyrics-file <lyrics-file>    UTF-8 lyrics file; '-' reads stdin
      --score-output <score-output>  Score file; defaults to the audio filename with a score extension
      --score-format <score-format>  Score export format; defaults to score extension, otherwise abc [possible values: abc, midi, musicxml]
  -o, --output <output>              Audio file; '-' writes binary stdout
      --format <format>              Audio format; defaults to output extension, otherwise flac [possible values: flac, mp3, wav]
      --example <example>            Built-in example number or saved prompt ID
      --duration <duration>          Seconds, capped at 600 (model decides when omitted)
      --seed <seed>                  Sampling seed; replay also depends on backend and concurrency
      --abc                          Write an ABC score before the music
      --score <score>                ABC file to follow
      --cover <cover>                Library song or audio file to cover
      --whole-song                   Render once after all music tokens
      --concurrency <concurrency>    Allow grouping with other requests; does not create N songs
  -h, --help                         Print help
```

## profile

```text
Benchmark four fixed songs on the selected backend

Usage: acemusic profile [OPTIONS]

Options:
      --json                       Print one JSON result
  -q, --quiet                      Suppress progress on stderr
      --yes                        Start without the interactive Run prompt
      --samples <samples>          Comma-separated sample IDs, e.g. 01,03,07,10
      --device <device>            Device ID from the profile options
      --bits <bits>                Comma-separated LM precisions: 4,8,16
      --mode <mode>                Comma-separated audio modes: stream,whole
      --concurrency <concurrency>  Comma-separated AR levels: 1,2,4
      --full                       Compare precisions, streaming and AR concurrency on that backend
      --list                       List saved performance reports
      --show <show>                Read a report by ID, 'latest', or the bundled 'reference'
      --compare <compare>          Compare the resulting report with a saved report ID
  -o, --output <output>            Write the complete report as Markdown (.md) or JSON
      --save <save>                Also write the complete report as JSON to this file, replaced atomically
  -h, --help                       Print help
```

## examples

```text
List built-in or saved example prompts

Usage: acemusic examples [OPTIONS]

Options:
      --json                 Print one JSON result
  -q, --quiet                Suppress progress on stderr
      --language <language>  Language code, or instrumental
      --style <style>        Match part of a style or family
      --mine                 List saved prompts
  -h, --help                 Print help
```

## prompt

```text
Save or delete a reusable prompt

Usage: acemusic prompt [OPTIONS] <action> <value>

Arguments:
  <action>  [possible values: save, rm]
  <value>   Description to save or prompt ID to delete

Options:
      --json                       Print one JSON result
  -q, --quiet                      Suppress progress on stderr
      --lyrics <lyrics>            Lyrics text
      --lyrics-file <lyrics-file>  UTF-8 lyrics file; '-' reads stdin
      --name <name>                Prompt name
      --language <language>        Language label
      --style <style>              Style label
  -h, --help                       Print help
```

## list

```text
List the song library

Usage: acemusic list [OPTIONS]

Options:
      --json           Print one JSON result
  -q, --quiet          Suppress progress on stderr
      --limit <limit>  Maximum rows; 0 for all [default: 20]
  -h, --help           Print help
```

## show

```text
Show song details, lyrics and score

Usage: acemusic show [OPTIONS] <song>

Arguments:
  <song>  Song ID, unique ID prefix or exact title

Options:
      --json     Print one JSON result
  -q, --quiet    Suppress progress on stderr
      --score    Print only the ABC score
      --lyrics   Print only the lyrics
      --caption  Print only the description
  -h, --help     Print help
```

## score

```text
Read, transcribe or export a song's score

Usage: acemusic score [OPTIONS] <song>

Arguments:
  <song>  Song ID, unique ID prefix or exact title

Options:
      --json             Print one JSON result
  -q, --quiet            Suppress progress on stderr
  -o, --output <output>  Score file; '-' writes the score to stdout
      --format <format>  Score format; defaults to output extension, otherwise abc [possible values: abc, midi, musicxml]
  -h, --help             Print help
```

## ps

```text
Show model and task status without starting models

Usage: acemusic ps [OPTIONS]

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## pause

```text
Pause a generation from another terminal or script; keep models loaded

Usage: acemusic pause [OPTIONS] [song]

Arguments:
  [song]  Song ID, unique ID prefix or exact title

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## stop

```text
Stop a song; keep models loaded (use service stop to exit the service)

Usage: acemusic stop [OPTIONS] [song]

Arguments:
  [song]  Song ID, unique ID prefix or exact title

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## resume

```text
Resume a paused song

Usage: acemusic resume [OPTIONS] [song]

Arguments:
  [song]  Song ID, unique ID prefix or exact title

Options:
      --json                         Print one JSON result
  -q, --quiet                        Suppress progress on stderr
      --score-output <score-output>  Score file; defaults to the audio filename with a score extension
      --score-format <score-format>  Score export format; defaults to score extension, otherwise abc [possible values: abc, midi, musicxml]
  -o, --output <output>              Audio file; '-' writes binary stdout
      --format <format>              Audio format; defaults to output extension, otherwise flac [possible values: flac, mp3, wav]
  -h, --help                         Print help
```

## retake

```text
Keep a prefix and regenerate the rest

Usage: acemusic retake [OPTIONS] --at <at> <song>

Arguments:
  <song>  Song ID, unique ID prefix or exact title

Options:
      --json                         Print one JSON result
  -q, --quiet                        Suppress progress on stderr
      --score-output <score-output>  Score file; defaults to the audio filename with a score extension
      --score-format <score-format>  Score export format; defaults to score extension, otherwise abc [possible values: abc, midi, musicxml]
  -o, --output <output>              Audio file; '-' writes binary stdout
      --format <format>              Audio format; defaults to output extension, otherwise flac [possible values: flac, mp3, wav]
      --at <at>                      Seconds to keep
      --seed <seed>                  New sampling seed
  -h, --help                         Print help
```

## export

```text
Save a song's audio

Usage: acemusic export [OPTIONS] <song>

Arguments:
  <song>  Song ID, unique ID prefix or exact title

Options:
      --json                         Print one JSON result
  -q, --quiet                        Suppress progress on stderr
      --score-output <score-output>  Score file; defaults to the audio filename with a score extension
      --score-format <score-format>  Score export format; defaults to score extension, otherwise abc [possible values: abc, midi, musicxml]
  -o, --output <output>              Audio file; '-' writes binary stdout
      --format <format>              Audio format; defaults to output extension, otherwise flac [possible values: flac, mp3, wav]
  -h, --help                         Print help
```

## upload

```text
Add an audio file to the library

Usage: acemusic upload [OPTIONS] <file>

Arguments:
  <file>  

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```

## edit

```text
Change song title or uploaded lyrics/description

Usage: acemusic edit [OPTIONS] <song>

Arguments:
  <song>  Song ID, unique ID prefix or exact title

Options:
      --json                       Print one JSON result
  -q, --quiet                      Suppress progress on stderr
      --lyrics <lyrics>            Lyrics text
      --lyrics-file <lyrics-file>  UTF-8 lyrics file; '-' reads stdin
      --title <title>              Song title
      --description <description>  Uploaded song description
  -h, --help                       Print help
```

## sheetsage2

```text
Check or configure SheetSage2

Usage: acemusic sheetsage2 [OPTIONS] [folder]

Arguments:
  [folder]  Folder containing SheetSage2/, MERT-v2-FullSong/ and .venv/

Options:
      --json   Print one JSON result
  -q, --quiet  Suppress progress on stderr
  -h, --help   Print help
```
