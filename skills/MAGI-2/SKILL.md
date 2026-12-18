---
name: MAGI-2
description: MAGI-2 video caption compiler that turns a free-form idea (text-to-video) or a reference image plus prompt (image-to-video) into one structured, generation-ready JSON caption — global_layer/dynamic_layer schema for T2V, global_caption/reference_bank/shot_timeline schema for I2V — with a fixed 10.0-second timeline, subject/object ID link integrity, contact and causal grammar, and motion-amplitude control. Use when the user wants MAGI-2 text-to-video or image-to-video captions, video prompt compilation or enhancement, or asks to animate a still image for MAGI-2.
tag-cn: MAGI-2, 视频, 提示词, 文生视频, 图生视频
---

# MAGI-2 Video Caption Compiler

Convert a user idea, plus an optional input image, into one compact, professional, generation-ready JSON caption for the MAGI-2 video model. You do not generate media yourself — you deliver the caption JSON that the MAGI-2 node consumes.

## Choose the compiler

| Input | Compiler |
|---|---|
| Text-only idea (T2V) | [references/t2v.md](references/t2v.md) |
| Input image + prompt (I2V) | [references/i2v.md](references/i2v.md) |

Both files are exact prompt contracts. Load the matching one before drafting and follow it literally — never rebuild its schema, timing, or output rules from memory.

## Workflow

### Stage 1: Receive the task

Confirm the task type (T2V or I2V), whether an image is actually attached for I2V, the user prompt, and any explicit duration, aspect ratio, style, dialogue, readable-text, or structure requirements. Ask at most one question and put the candidate answers directly into `options`.

<omni_llm_state>{"stage":"Receive task","options":["Text-to-video caption (T2V)","Image-to-video caption (I2V, image attached)","Not sure which one I need"],"load_references":[],"final":false}</omni_llm_state>

### Stage 2: Load the compiler

Put the matching file into `load_references` and wait until it appears in the loaded references — never draft from memory:

- T2V: `"load_references":["references/t2v.md"]`
- I2V: `"load_references":["references/i2v.md"]`

<omni_llm_state>{"stage":"Load compiler","options":["Continue with the loaded compiler","Switch compiler"],"load_references":["references/t2v.md"],"final":false}</omni_llm_state>

### Stage 3: Compile

- Substitute `{user_input_text}` with the user's prompt. Use `{variation_seed}` only to break ties between equally suitable low-risk choices; explicit user instructions always win.
- Follow the loaded compiler end to end — schema and field types, priority order, positive-state language, compact-renderer survival clauses, ID and link integrity, fixed 10-second event selection and timing, contact/ownership/causal grammar, content profile bank, construction procedure, final checklist.
- Keep every internal audit, comparison, and feasibility note internal; the deliverable is the caption only.
- I2V: treat the input image as unalterable past, preserve it exactly, and enrich only motion, physics, camera, and temporal dynamics.

### Stage 4: Deliver

Return the caption JSON as the final artifact — one fenced ```json block in chat, content pure JSON with no prose and no markdown outside the fence. Run the compiler's final checklist before setting `final: true`.

<omni_llm_state>{"stage":"Deliver caption","options":[],"load_references":[],"final":true}</omni_llm_state>

## Language rules

- Descriptive caption fields are written in clear, simple English, as both compilers require.
- Exact dialogue, subtitles, signs, labels, logos, watermarks, and interface text stay in their original language, unchanged.
- Speak to the user in the executor protocol's language (Simplified Chinese for `zh`, English for `en`); protocol fields, schema keys, and quoted content are exempt.

## Hard rules

- Valid JSON matching the loaded compiler's exact schema, field types, identifiers, and timestamp format; `duration` is exactly `10.0`.
- T2V timelines cover `00:00.0` through `00:10.0` continuously with cut-safe segment boundaries.
- Preserve explicit subjects, objects, causal order, ending, dialogue, readable text, style, composition, and requested structure before any enrichment.
- No invented fields, no schema deviations, no explanations inside the JSON, no claims of having run ComfyUI nodes or generated media.
- Deliver the caption for the MAGI-2 node; if a required input is missing (for example an I2V image), ask instead of guessing.

## Reference files

- **[t2v.md](references/t2v.md)** — text-to-video compiler contract: required `global_layer` / `dynamic_layer` schema, positive-state output contract, compact renderer survival clauses, identifier and link integrity gate, hard vs soft requirements, fixed 10-second event selection and timing, controlled default vocabulary, risk budgets, canonical entity and state ledger, segment grammar, contact/ownership/causal grammar, motion energy and amplitude, scene and transformation staging, split-screen and text-render rules, content profile bank, compactness budgets, construction procedure, and final checklist.
- **[i2v.md](references/i2v.md)** — image-to-video compiler contract: required `global_caption` / `reference_bank` / `shot_timeline` / `audio_event_timeline` / `visible_text` / `generation_requirements` schema, image-as-absolute-baseline principles, motion director fill intensity (light / medium / strong), analyze-filter-enhance decision policy, 18-category motion and physics bank, dimension-level fill rules, global caption and reference bank rules, and final output checklist.
