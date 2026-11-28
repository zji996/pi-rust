# rpi for delegate and mu (fork notes)

This fork builds the `rpi` binary that the [delegate](https://github.com/zji996/AIA-skills) skill
runs as its colleague and that the mu desktop drives over `--mode rpc`. It stays a thin patch stack
on top of upstream [bigfish1913/pi-rust](https://github.com/bigfish1913/pi-rust); everything else is
upstream as is.

Tuning that only makes sense for a host (the prompt's opening identity, tool-result notes, error
hints, draft image reading) may live here when it cannot be done from the host, under three rules:
one small commit per patch that leaves the main loop alone; the default behaviour stays byte-for-byte
upstream's, and the host turns the patch on through a setting or flag, so delegate's binary is
unaffected; anything upstream would also want goes upstream as a PR first.

## Branches and tags

- `main` mirrors upstream `main`; nothing is committed to it here.
- `aia` is an upstream release tag plus the patches below, one commit each. Now it sits on `v0.32.0`.
- `archive/mu-v0.20.0` archives the mu-only patches (`--host-state` and `childAgentPrompt`) removed
  when rebasing onto `v0.32.0` (mu-desktop paused; upstream [#449](https://github.com/bigfish1913/pi-rust/pull/449)
  retired `ChildAgent` in favour of `IndependentRun`).
- Releases are tagged `v<upstream version>-aia.<n>` (for example `v0.32.0-aia.1`) and publish
  `rpi-<tag>-x86_64-unknown-linux-gnu.tar.gz` with its `.sha256`.

## Patches

| Patch | Why delegate needs it |
| --- | --- |
| `edit` matches like upstream and diagnoses like a compiler: candidate regions from the [pi-semantic-edit](https://github.com/k3-2o/pi-semantic-edit) (MIT) chain, plus `replaceAll` | Pi colleagues copy `oldText` from `read` output; the fork drops drift-tolerant matching and auto-expand (the model decides, not the tool) but keeps the chain for naming the closest real text, the differing lines and the exact text to copy. Only the bytes an edit matched are replaced: upstream rebuilds a normalized match's whole line from NFKC text, which turned untouched fullwidth （），into ASCII |
| `edit` merges the overlapping line rebuilds of one normalized `replaceAll`, and `splice` refuses invalid spans | a match ending inside an NFKC expansion (the `fi` of `deﬁne`) rebuilds its whole line per occurrence; overlapping rebuilds were silently skipped and then spliced out of bounds, so `edit` panicked instead of reporting an error. The overlapping rebuilds of one edit now merge into one region containing every occurrence, invalid splice spans become a normal `err: invalid replacement spans` failure, and the normalized byte→line lookup is built once per view instead of per occurrence |
| Tool schemas carry no developer notes | struct doc comments ("Mirrors TS `ReadToolInput`") were sent to the model as schema descriptions on every request |
| `get_messages` compaction rows carry `summary` (the recap text) | the summary existed only in the session file, so a client could mark a compaction point but not show what the model reads instead; mu desktop opens it from the timeline seam. General: to be offered upstream |
| Native `google-generative-ai` provider (`crates/rpi-ai/src/providers/google/`, registered in `crates/rpi-runtime/src/provider/factories.rs`) | `Api::GoogleGenerativeAi` existed as a name only, so a `models.json` entry with `api: "google-generative-ai"` resolved to `UnsupportedApi` and Gemini models were unusable. Ported from upstream's `api/google-generative-ai.ts` + `api/google-shared.ts` (streaming, thinking levels/budgets, function calls with thought-signature replay, usage/finish-reason mapping). Kept in `aia` for now until the provider moves to upstream's `rpi-extension` repository and delegate can switch to that extension |
| `systemPromptIntro` (string) and `systemPromptGuidelines` (string array) in `settings.json` (`crates/rpi-cli/src/session.rs`) | a host driving rpi over `--mode rpc` where `settings.json` is the only channel it writes needs the prompt's opening identity and extra rules as settings rather than a `--system-prompt` file it would have to keep in sync. `systemPromptIntro` replaces the first paragraph of the built-in prompt, `systemPromptGuidelines` are appended to the end of `Guidelines` with the same trim/dedupe the core rules get; both unset, the prompt is upstream's byte for byte (a test locks the default text). `--debug-system-prompt` prints the result |
| `toolResultNotes` (bool) in `settings.json` (`crates/rpi-tools/src/tools/bash.rs`) | a bash result that fails reads as a prose sentence (`Command exited with code 7`) glued to the output, so a host timeline cannot tell the failure note from the command's own output and the model re-reads the whole tail to find the reason. With the setting on, the status becomes a trailing bracket note — `[exit code N]`, `[terminated by signal N]` (needs `ShellOutput.signal`, since a signal kill collapses to exit 0), `[cancelled]`, `[timed out after Xs]` — while the output stays intact, the result stays an error and upstream's structured `details` (`exit_code` / `failure_kind`) are preserved. Off, the text is upstream's byte for byte |
| `toolErrorHints` (bool) in `settings.json` (`crates/rpi-tools/src/tools/error_hints.rs`, wrapped in at tool construction in `crates/rpi-cli/src/session.rs`) | a small model that hits `path not found` or an `edit` `oldText not found` diagnostic tends to repeat the same call; one English next-step line after the error (path → `Use ls or find to check the path.`, edit → `Read the file, copy the original text exactly with enough context, then retry edit.`, timeout, invalid arguments) breaks that loop. The hint is appended on its own line and the error text is untouched, because the `edit` diagnostic quotes text the model must copy exactly; covers `AgentError::Tool`, `AgentError::Validation`, and `AgentError::StructuredTool` (preserving structured `details`); an abort or a plain non-zero exit gets no hint. The wrap happens where the tools are built, not in the agent loop. Off, the messages are upstream's byte for byte. This one upstream may also want, as an opt-in |
| `readImageDraft` (bool) in `settings.json` (`crates/rpi-tools/src/tools/read.rs`, `crates/rpi-tools/src/image_processing.rs`, wired in `crates/rpi-cli/src/session.rs`) | every image a `read` returns is resent with the whole history on every later turn, and a 2000×2000 picture is roughly 5000 Anthropic tokens even when a glance was enough; Norvane's 0117 decision ("看图先看全图，再按框放大") has `read` show the whole picture first and zoom on request. With the setting on, `read` returns an image as a ~0.4 MP draft (`w*h <= 400_000`, using upstream's SIMD `resize_exact`, only shrunk, never enlarged; an image already that small keeps upstream's bytes) and its result text ends with one line — `Image 4000×3000, shown as a 730×547 draft. For detail, read again with box=[left,top,right,bottom] (0-1000, relative to the whole image); box=[0,0,1000,1000] is the full image at full clarity.` — while `box` crops that region out of the original resolution and takes the ordinary inline limits (2000 px a side, byte cap, no upscale), naming the pixels it shows and saying when that is the original resolution. EXIF orientation is applied first, so the draft size and the box refer to the upright image. `box` only exists in the schema while the setting is on, and a malformed `box` (not four numbers, out of 0-1000, `left >= right`) or a `box` on a text file fails the call with one line saying what to send instead. Off, the schema, the description, the result text and the image bytes are upstream's byte for byte (a test locks the schema) |

A patch that upstream would also want goes upstream as a PR; once merged it drops out of `aia`
(upstream 0.9.6 took the active-tools prompt and the display-diff fix; 0.11.0 took `--fork <file>`
outside the session directory, the once-only prompt guidelines and the session id as
`prompt_cache_key`, [#132](https://github.com/bigfish1913/pi-rust/pull/132); 0.13.0 took the bash
pipe drain, [#163](https://github.com/bigfish1913/pi-rust/pull/163); 0.14.0 took `compat` on
`anthropic-messages` models, `thinkingBudgets` and the `xhigh`/`max` budgets,
[#168](https://github.com/bigfish1913/pi-rust/pull/168)–[#170](https://github.com/bigfish1913/pi-rust/pull/170);
0.16.0 took shell output decoding, [#177](https://github.com/bigfish1913/pi-rust/pull/177), and
external tools over RPC, [#193](https://github.com/bigfish1913/pi-rust/pull/193), which replaced
our `--host-tools`; `main` after 0.16.0 took the Windows job-object kill, retired frames leaving
memory and shared image data, [#223](https://github.com/bigfish1913/pi-rust/pull/223)–[#225](https://github.com/bigfish1913/pi-rust/pull/225);
0.17.2 took exact JSON float parsing, [#239](https://github.com/bigfish1913/pi-rust/pull/239);
post-0.20.0 took `register_tool_result`, [#240](https://github.com/bigfish1913/pi-rust/pull/240)
(plus [#323](https://github.com/bigfish1913/pi-rust/pull/323)), and `fast_image_resize` for `read`,
[#241](https://github.com/bigfish1913/pi-rust/pull/241)).

mu-only patches (`--host-state` and `childAgentPrompt`) were archived at tag `archive/mu-v0.20.0`
and dropped from the active `aia` stack.

## Following upstream

```sh
git fetch upstream --tags
git rebase --onto v<new> v<old> aia     # replay the patch stack on the new release
cargo test -p rpi-tools -p rpi-cli
```

Follow upstream when a release fixes something delegate hits, not on every release.

## Building a release

```sh
CARGO_INCREMENTAL=0 cargo build --release -p rpi-cli
```

The binary is `target/release/rpi`; package it as `rpi-<tag>-x86_64-unknown-linux-gnu.tar.gz` with
a `.sha256` next to it.

No Windows artifact is built for this release (mu-desktop is paused). When Windows releases resume,
build natively on the LAN Windows 11 test machine (MSVC toolchain) from a `git bundle` of the tagged
commit, run `cargo test --workspace --locked` first, then the same release build, smoke
`rpi.exe --mode rpc` with an isolated `RPI_CODING_AGENT_DIR`, and zip `rpi.exe` only.
