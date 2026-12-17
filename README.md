# Argus

Watch cameras with a vision model and a decision tree you draw yourself.

Argus takes the newest frame from each camera, asks [Clef-flash](https://huggingface.co/Cloudflare/clef-flash)
structured questions about it, follows your IF/THEN tree to a result, and says what it sees in plain
language. It can log events with timestamps, save snapshots, call webhooks and show desktop alerts.
Everything runs on your own GPU and frames never leave the machine; the network is only used to
fetch the model from Hugging Face and for webhooks you set up.

![The tree builder editing the example tree: decision nodes wired to results, snapshots, a desktop alert and logged results](docs/builder.png)
*The tree builder, editing the example tree `argus/tree.front-door.json`.*

```
$ argus --tree argus/tree.front-door.json -s door=rtsp://user:pass@192.168.1.50/stream
Argus
  tree       ~/argus/argus/tree.front-door.json (5 nodes; logs 4 results as csv)
  cameras    door: rtsp://192.168.1.50/…
  pace       at most once every 1 s, frames resized to 896 px
  saves to   ~/argus/argus/logs and ~/argus/argus/snapshots
  dashboard  http://127.0.0.1:8765 (optional)
  Ctrl+C stops it.
14:02:11  Loading Clef onto the GPU…
14:02:37  Clef ready in 26.2 s. Watching 1 camera, at most once every 1 s.
14:05:40  ▶ Delivery — A person in a courier uniform dropping off a package.
14:05:40  ◉ snap_delivery (snapshot): ~/argus/argus/snapshots/snap_delivery/20261216-140540-212.jpg
14:05:43  ▶ Package on the porch — A large box on the porch.
14:05:44  ≡ logged: Package on the porch started
```

## How it works

- **A tree of nodes.** Each node asks Clef several questions about the frame in one call:
  yes/no (a probability), multiple choice, or a score on a scale you describe.
- **Rules on the answers** decide what happens next: go to another node, reach a result
  ("Delivery"), fire actions, or just add words to the description. A node can follow the first
  matching rule or every matching rule.
- **A plain-language sentence** is put together from the answers along the path, using short
  phrases you attach to rules and answers. Clef only fills in the answers, so the sentence can't
  describe anything it wasn't asked about.
- **Several cameras** share the one model and take turns, each analysed at most once per interval.

On an RTX 4090 a node with five questions takes about 150 ms at the default 896 px frame width.

## Requirements

- Linux with an NVIDIA GPU that has about 20 GB of free memory (developed on an RTX 4090, 24 GB)
- Python 3.12 and the packages in `requirements.txt`
- About 19 GB of disk for the model, downloaded on first run

**Sharing the GPU.** If another program holds too much video memory, Argus says which one and how
much it uses, waits, and loads Clef once there is room. If the GPU fills up while Argus runs, it
skips frames until memory frees up, then carries on. Every message also goes to
`argus/logs/argus.log` (or `DIR/logs/argus.log` with `--path`), so you can read back what happened.

## Install

```bash
git clone https://github.com/Robbinjm/argus.git
cd argus
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ln -s "$PWD/bin/argus" ~/.local/bin/argus
```

`bin/argus` uses the project's `.venv`. To use another Python environment, set `ARGUS_PYTHON`.

## Quick start

```bash
argus --tree argus/tree.front-door.json --source rtsp://user:password@192.168.1.50:554/stream
```

Without `--tree`, Argus runs `argus/tree.json`, which is where the builder saves by default.

### Cameras

A source can be an `rtsp://` or `http://` address, a webcam number (`0`), or a video file (it loops).

```bash
argus -s door=rtsp://user:pass@192.168.1.50/stream -s yard=rtsp://user:pass@192.168.1.51/stream
argus --sources cameras.txt
```

A sources file has one camera per line, `name = address` or just the address, with `#` for
comments. It keeps passwords out of your shell history; `chmod 600` it. With no `--source` or
`--sources`, Argus uses the cameras saved from the dashboard in `argus/config.json`.

### Options

| Option | |
|---|---|
| `-t, --tree FILE` | The tree to run (default `argus/tree.json`) |
| `-s, --source [NAME=]SOURCE` | A camera; repeat for more |
| `--sources FILE` | Read cameras from a file |
| `--path DIR` | Save the event log and snapshots under `DIR/logs` and `DIR/snapshots` (default: the `argus/` folder) |
| `--interval SECONDS` | Analyse each camera at most this often (default 1) |
| `--width PX` | Resize frames to this width before analysis (default 896) |
| `--no-dashboard` | Don't serve the web dashboard |
| `--port PORT` | Dashboard port (default 8765) |
| `-q, --quiet` | Only print startup lines and problems |

## Designing trees: the builder

```bash
python3 treebuilder/serve.py      # then open http://127.0.0.1:8766
```

The builder is a node editor that needs no GPU and only the Python standard library.

- **Draw the tree:** add decision nodes, write their questions, and wire each rule's ● to the next
  node, a result or an action. Scroll to zoom and drag to pan.
- **Write the sentences:** each rule has a **Says** phrase (`{count}[ {courier}] {activity}`), and
  each question can say how its answers read (yes → "in a courier uniform").
- **Test it:** **▶ Test** runs the tree as drawn, saved or not, on an image, a video, a camera, or
  one of the running Argus's cameras. It shows the sentence, every node's answers, which nodes were
  skipped and why, and what would have been logged or fired. Tests need Argus running for the model;
  the builder can start a paused copy for you.
- **Save it:** **Compile & export → Save to Argus** checks the tree and writes `argus/<name>.json`.
  A running Argus notices when the tree file it's running (`--tree`, default `tree.json`) changes,
  and switches to the new version on its next frame without a restart. Changes to Argus's own code
  need a restart.

## Results, actions and the event log

- **Results** are labels such as "Delivery". The results a frame reaches become its headline.
- **Actions** hang off rules: **snapshot** (the full-size frame and a .json of the answers),
  **log** (a row in the event log), **webhook** (POSTs the event as JSON) and **notify** (a desktop
  alert). Each action has its own settings: how many frames its rule must match first, whether it
  fires once per occurrence, and a cooldown. So a person standing at the door gives one snapshot,
  not one a second. A log action and a snapshot action on the same rule can need different numbers
  of frames.
- **The event log** records results you tick with "Log when this happens": a row when it starts, a
  row when it ends with how long it lasted, or a row on every frame. Each logged result has its own
  frame count too. It's kept as CSV or JSON lines (one file a day) or a SQLite database. Columns:
  time, camera, event, result, duration, the sentence, all results on that frame, frame number, a
  note, and every answer.

### Frames are about seconds, not fractions of one

Each camera is analysed at most once per `--interval` (default 1 s), so **5 frames is about 5
seconds** on that camera, longer with several cameras or a big tree. Each camera counts its own
frames. One missed frame in between doesn't reset a count; two in a row do. With 1 frame, any miss
resets it. The builder's **▶ Test** panel shows the count building up frame by frame.

## What the terminal shows, and what gets saved

The terminal has two kinds of lines, and they follow different settings:

| Line | Meaning | Follows |
|---|---|---|
| `▶ Armed person — …` | The camera's status changed | `stable_ticks` in `argus/config.json` (default 2): a new headline has to hold that many frames in a row. The same for every camera and result |
| `◉ snap_visitor (snapshot): …` | An action fired | That action's frame count, once and cooldown in the tree |
| `≡ logged: Delivery started` | A logged result started or ended | That result's "Log when this happens" settings in the tree |
| `· snap_visitor didn't fire: the rule matched 3 frames, it needs 5` | A rule matched for a while but stopped before its frame count | The action's frame count |
| `✕ …`, `… Waiting for GPU memory` | Problems with the camera, the model or the GPU | |

So a status line can appear without any action firing: it needs 2 frames, while an action may need
more. Both kinds of line show up in `argus.log`, but only actions and logged results write to the
event log.

What ends up in `argus/logs/` (or `DIR/logs/` with `--path`):

| File | What's in it |
|---|---|
| `argus.log` | Every terminal line, with the date. A plain record of what happened, for reading back later |
| `events-YYYY-MM-DD.csv` (or `.jsonl`, or `events.db`) | The event log: only rows the tree asks for, from **log** actions and logged results. Open it in a spreadsheet |

Snapshots go to `argus/snapshots/<action>/` as a `.jpg` with a `.json` of the answers beside it.

## The dashboard (optional)

http://127.0.0.1:8765 shows each camera's latest analysed frame, the result and sentence, every
node's answers with recent history, state changes, fired actions, and the event log with CSV
downloads. You can also edit the tree, change a camera, and ask Clef a one-off question about the
current frame there.

## Tree format

Trees are JSON. A small one:

```json
{
  "state": "One frame from a camera looking at a front door.",
  "root": "scan",
  "nodes": {
    "scan": {
      "questions": {
        "person": {"type": "noul", "instructions": "Is at least one person visible?"},
        "light": {"type": "score", "instructions": "How clearly can the scene be seen?",
                  "criteria": ["Too dark to judge", "Dim", "Clear"]}
      },
      "branches": [
        {"when": {"q": "light", "lt": 0.6}, "outcome": "Too dark to judge"},
        {"when": {"q": "person", "gte": 0.5}, "outcome": "Someone at the door", "say": "someone at the door"},
        {"outcome": "All quiet"}
      ]
    }
  }
}
```

The full reference (conditions, `follow`, phrases, actions, logging) is at the top of
[`argus/server.py`](argus/server.py). `argus/tree.front-door.json` uses every feature.

## Privacy

- The dashboard and the builder only listen on 127.0.0.1 and refuse requests addressed to any
  other host name.
- Camera passwords are never shown, either on screen or in the terminal; only the camera's host is.
  Cameras saved from the dashboard live in `argus/config.json`, readable only by you.
- Webhook URLs are stored in the tree file in plain text, so treat a URL that carries a token like a
  password.

## Layout

```
argus/server.py              camera loop, Clef calls, actions, event log, dashboard API, command line
argus/treecheck.py           tree checking and sentence building (shared with the builder)
argus/dashboard.html         the dashboard
argus/tree.front-door.json   example tree
treebuilder/serve.py         the builder's server
treebuilder/index.html       the builder
clef_client.py               loads Clef-flash and asks it questions
bin/argus                    launcher
```

## Credits

[Clef-flash](https://huggingface.co/Cloudflare/clef-flash) is by Cloudflare, released under
Apache-2.0 and post-trained from Qwen3.5-9B.

## Developing

Logs, snapshots, camera settings, your own trees and test media are ignored by git (see
`.gitignore`). A pre-commit check also refuses commits that include Argus output or a camera
address with a real password. Turn it on once per clone:

```bash
git config core.hooksPath .githooks
```

## License

MIT; see [LICENSE](LICENSE). Clef-flash itself is under its own Apache-2.0 license.
