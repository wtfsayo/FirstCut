# FirstCut: a local video editor for talking-head recordings

FirstCut turns a single-speaker English video into a rough cut you can revise. It transcribes speech locally, trims pauses and repeated takes, levels the voice, and exports captioned MP4s in landscape and portrait. Use it from the **command line**, a **Python script**, or an AI agent over the **Model Context Protocol (MCP)**.

The edit lives in `edit.json`. If FirstCut cuts a pause you wanted to keep, remove that interval and render again. You don't have to transcribe the recording twice. Web searches for B-roll are off by default.

[Quickstart](#quickstart) · [Example edit](#example-edit) · [Review cuts](#how-do-i-undo-a-cut-or-fix-a-caption) · [Automatic B-roll](#how-does-automatic-b-roll-work) · [Python and MCP](#python-and-mcp)

## Quickstart

You'll need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), FFmpeg with `ffprobe`, and aria2 for downloads. Install the system tools with `brew install ffmpeg aria2` on macOS or `sudo apt install ffmpeg aria2` on Ubuntu 24.04.

From the repository root, run:

```sh
uv sync --locked
uv run firstcut doctor
uv run firstcut edit interview.mp4 -o story --size 540
```

Replace `interview.mp4` with your recording and choose a new or empty output folder. The first edit downloads about 148 MB of Whisper `base.en` model files. `doctor` checks for FFmpeg's H.264 and AAC encoders and the audio filters FirstCut needs.

| Output in `story/` | What you get at `--size 540` |
| --- | --- |
| `landscape.mp4` | 960 × 540 video with captions you can turn off |
| `vertical.mp4` | 540 × 960 video with face-aware framing and burned-in captions |
| `captions.srt` | Subtitles timed to the edited video |
| `edit.json`, `words.json` | The cut list, shot plan and word timestamps for revisions |

`--size` sets the short edge in pixels. Choose `360`, `540`, `720` or `1080` (default). Use `--aspect landscape` or `--aspect vertical` to render just one version.

For a standalone `firstcut` command, run `uv tool install .` from this checkout. The [distribution](pyproject.toml) is `firstcut-video`. The package named `firstcut` on PyPI is a different project.

## Example edit

No footage handy? Run the [evaluation script](examples/evaluate.py) in a fresh directory. It downloads [Sandra's 44-second Wikitongues recording](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sandra_speaking_English_and_Guyanese_Creole.webm), verifies its checksum and renders both formats.

```sh
uv run python examples/evaluate.py demo
```

In a **FirstCut 0.1.0** run with `--web`, the editor trimmed one restart and one pause. The 43.98-second recording became **41.90 seconds**. FirstCut left five uncertain moments in the video for a person to review.

When Sandra said "fly in a plane," FirstCut selected [a CC0 airplane photo by Tgasrio](https://commons.wikimedia.org/wiki/File:Airplane_in_el_nido_airport.jpg) for 19.4–22.4 seconds. It labeled the image as an illustration. The photo doesn't document Sandra's flight.

```sh
uv run python examples/evaluate.py demo-web --web
```

The script decodes both MP4s and checks frame counts, audio duration, matching audio across formats, subtitles and credits. It saves the measurements in `cut/checks.sqlite` under the chosen directory. This is one recording, not an accuracy benchmark. Web results change as providers update their catalogs or limit requests.

## How do I undo a cut or fix a caption?

Run `analyze` instead of `edit` to inspect the decisions before encoding video. `review` prints the retained transcript, cuts, uncertain moments, cutaway times, credits and missing files as JSON.

```sh
uv run firstcut analyze interview.mp4 -o draft
uv run firstcut review draft
```

1. **Restore speech.** In `draft/edit.json`, remove the unwanted `[start, end]` pair from `cuts`. For example, removing `[8.2, 9.1]` restores that part of the original recording, even if an earlier cut moved it in the export.
2. **Correct a caption.** Edit the text in a `[start, end, text]` entry in `draft/words.json`. If a cutaway uses that phrase, update its `phrase` in `edit.json` too.
3. **Check the join.** Run `review` again, then render a short section and listen. A hesitation can be intentional. Check names, numbers and short words against the recording.

```sh
uv run firstcut review draft
uv run firstcut render draft --start 6 --end 12 --aspect vertical --size 540
uv run firstcut render draft
```

**Cuts and render ranges use seconds in the original recording.** A preview replaces the requested MP4, `captions.srt` and the `mix.sqlite` audio audit in that folder. The last command renders the full edit again. FirstCut leaves the source video untouched and writes a `.txt` transcript beside it if one doesn't exist.

`transcript.txt` and `review.json` in the project folder describe the initial edit. Use `review` for the current transcript and placements after changing the JSON.

<details>
<summary>Apply corrections, adjust the sound or change the shot plan</summary>

To apply corrections during a new analysis, save this as `notes.json` and run `uv run firstcut analyze interview.mp4 -o corrected --review notes.json`:

```json
{
  "source": "interview.mp4",
  "corrections": [[4.2, 4.9, "shot put"]],
  "cuts": [[0, 2.5]]
}
```

Corrections replace words whose midpoints fall in the interval. Use ordered, nonoverlapping intervals. The `source` must match the recording's filename.

For an existing dialogue mix, pass `--dialogue voice.flac` during analysis. It must align with the full, uncut video. FirstCut adjusts denoising to the recording unless you set `denoise` from `0` to `1` in `edit.json`. Graphic sound effects are off by default. `uv run firstcut-isolate --help` lists the separate weights needed for optional speaker isolation.

Each shot in `edit.json` has an `at` time and a `template`. Start the first shot at `0`. Templates include `camera`, `push`, `headline`, `split`, `board`, `compare`, `chapter` and `takeaway`. Set `focus` from `0` (left) to `1` (right) to adjust framing. Use `[source second, label]` pairs in `items` for timed reveals.

</details>

## Does FirstCut work offline?

**Yes, after setup.** FirstCut runs transcription, speech cleanup, framing and rendering on your computer. No cloud transcription account or GPU is required for the default Whisper CPU workflow. To prepare before going offline, run `uv run firstcut models` while connected.

| Operation | What leaves your computer |
| --- | --- |
| Local `analyze`, `edit`, `review` and `render` | No recording or transcript upload. Missing model files require a download. |
| `research`, `edit --auto-broll` or the `--web` example | Short search phrases from retained speech, which can include names. FirstCut doesn't send the recording or full transcript to media providers. |
| An MCP client calling `review` | The client receives the retained transcript and project details. Its own data policy applies. |

Set `FIRSTCUT_CACHE` to change the default `~/.cache/firstcut` location. `uv run firstcut models --web` preloads Whisper, CLIP and WordNet (about 315 MB total). Searching online collections still requires internet access. On Apple silicon, `--engine vox` can use an existing `vox fetch -m ultra` model and `parakeet-mlx` installation.

## How does automatic B-roll work?

FirstCut looks for subjects in the speech you kept. It checks source metadata and license terms, then uses CLIP locally to compare candidate images or video frames with the spoken subject. If no candidate passes, the speaker stays on screen.

To add B-roll to the `draft` project, run:

```sh
uv run firstcut research draft
uv run firstcut review draft
uv run firstcut render draft
```

For a new recording, `uv run firstcut edit interview.mp4 -o story-web --auto-broll --plan-only` stops after research so you can review the choices before rendering.

The [search code](src/firstcut/research.py) queries Wikipedia, Wikimedia Commons and Openverse. [Collection-specific searches](src/firstcut/publishers.py) cover Smithsonian Open Access, DVIDS Warrior Games footage and South African legislation. Check `broll.json` for rejected candidates and provider errors. Check `credits.txt` against the original source pages before publishing. A visual match can't establish identity, date or permission.

Use `--share-alike` only if you can release the adaptation under CC BY-SA 4.0. Keep the applicable credits with your export.

Research preserves manual inserts and runs once per project. For another search, use `uv run firstcut edit draft --restyle -o alternate --auto-broll --plan-only`. This keeps the words, cuts and audio settings but rebuilds the shot plan and replaces the inserts in a new folder.

<details>
<summary>Use your own photos, video clips or media library</summary>

Save a visual brief as `brief.json` next to your image. Choose a phrase that occurs in the retained speech, then run `uv run firstcut edit interview.mp4 -o custom --visuals brief.json`.

```json
{
  "hook": "How does it work?",
  "credit": "Workshop photo by the speaker, used with permission.",
  "inserts": [
    {"phrase": "the workshop", "file": "room.jpg", "label": "Workshop"}
  ]
}
```

Replace the example credit with the actual attribution. Paths are relative to the brief. `occurrence` starts at `1`. Set `lead` and `tail` in seconds, or use `vertical` for a separate portrait asset. Cutaway audio stays muted.

For a reviewed library, add `library` entries like inserts with an `asset` containing `title`, `author`, `source`, `license`, `license_url` and, for video, `duration` in seconds. To match by content rather than fixed phrases, pass `--archive catalog.json` to `research`. This still enables web searches. Tesseract reads archived document sections. Poppler enables online legislative excerpts.

</details>

## Python and MCP

The [Python API](src/firstcut/api.py) and [local MCP server](src/firstcut/server.py) expose the same five operations. CLI commands return JSON on stdout and send progress to stderr.

| Operation | When to use it |
| --- | --- |
| `analyze` | Create a project without rendering. |
| `edit` | Create a project and export it in one call. |
| `review` | Read the current edit without writing files or searching the web. |
| `research` | Search for credited cutaways and add matches to the project. |
| `render` | Export the current project without repeating transcription. |

### Edit a video with Python

Run this in the project environment with `uv run python`:

```python
import firstcut

plan = firstcut.analyze("interview.mp4", output="python-cut")
project = plan["project"]
review = firstcut.review(project)
print(review["transcript"])
print(review["flagged"])
if not review["missing"]:
    print(firstcut.render(project, size=540)["videos"])
```

### Connect an MCP client

Run `uv sync --locked --extra mcp`. Configure a local stdio server with the absolute path to `.venv/bin/firstcut-mcp` as its command. For clients that use `mcpServers`, replace the example path below:

```json
{
  "mcpServers": {
    "firstcut": {"command": "/absolute/path/to/FirstCut/.venv/bin/firstcut-mcp"}
  }
}
```

Use absolute paths for recordings and projects. The server runs with your filesystem permissions. Give a trusted client a narrow task, for example:

> Analyze the recording and show me the proposed cuts and flagged moments. Wait for my approval before searching the web or replacing any exports.

## Tests and license

Run `uv run python -m unittest discover -s tests` for project and editing tests. With Lean installed, run the optional [timeline checks](proofs/timeline) to compare frame selection, protected cutaway windows and license decisions against the Python implementation. These checks don't judge editorial quality.

```sh
(cd proofs/timeline && lake build)
for file in proofs/timeline/*link.py; do uv run python "$file"; done
```

FirstCut's original code uses the [MIT license](LICENSE). Models, dependencies and footage have separate terms. See [NOTICE](NOTICE) and the [example source record](examples/sources.json). The Wikitongues recording by Wikitongues and Elise Lieberman and the edited example are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The repository doesn't bundle the recording or downloaded B-roll.
