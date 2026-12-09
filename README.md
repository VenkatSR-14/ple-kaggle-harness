# Physical-Engineering's Last Exam

Kaggle competition: build an agent harness, pair it with one Google-sponsored model, and have that agent finish real engineering jobs.

Competition page: https://www.kaggle.com/competitions/physical-engineerings-last-exam

## What the task is

There are 85 expert-reviewed tasks across structural, civil, electrical, and mechanical engineering. Twenty-nine are public dev tasks. Fifty-six are hidden and used for the leaderboard.

Each task is a project folder: drawings, specs, spreadsheets, soil data, CAD. The deliverable changes by task. It might be a calculation memo, a spreadsheet, a drawing, a cost study, or a 3D model. A task can run for up to 6 hours.

The model never sees the folder by itself. The harness is the program around the model. It sends the task to the model, runs the tools the model asks for, and repeats until the deliverable is written.

## What a harness is

A harness is one program: a tool-calling loop plus the rules that steer it. Cursor is this kind of program. The entry has to be our own, running in the competition container.

On each step:

1. The harness sends the task, and whatever the model still needs, to the model.
2. The model replies with the next action: read a file, write a file, run a command, or use a local spreadsheet or CAD tool.
3. The harness performs that action in the task container and sends the result back.
4. This repeats until the deliverable is on disk. The harness then sends a short summary and stops.

The model chooses each tool call. The harness decides the direction, which tools exist, when to stop exploring, and whether the result is good enough. Python that reads a file, writes a file, or runs a command is part of the harness.

The model can use only the task folder. There is no web. Inside that folder it can calculate and edit files through the shell and the task's local tools.

## The one model

The submitted harness calls exactly one model. The 11 names below are the allowed choices, not a list to put in the code.

Set that choice in `submission.yaml` as `model_api`. The evaluator supplies the endpoint and key. A call to any other model is rejected. Our own API keys are not part of the entry.

| `model_api` | Model |
|---|---|
| `google-cloud/gemini-4-argon` | Gemini 4 Argon |
| `google-cloud/gemini-4-carbon` | Gemini 4 Carbon |
| `google-cloud/gemini-4-neon` | Gemini 4 Neon |
| `google-cloud/gemini-4-hydrogen` | Gemini 4 Hydrogen |
| `google-cloud/gemini-3.8-flash` | Gemini 3.8 Flash |
| `google-cloud/gemini-3.1-pro-preview` | Gemini 3.1 Pro (preview) |
| `google-cloud/claude-opus-5-5` | Claude Opus 5.5 |
| `google-cloud/gpt-oss-120b` | gpt-oss 120B |
| `google-cloud/glm-5.2` | GLM 5.2 |
| `google-cloud/gemma-4-26b` | Gemma 4 26B A4B |
| `google-cloud/llama-4-maverick` | Llama 4 Maverick 17B 128E |

`submission.yaml` names `google-cloud/gemini-4-neon` for the contest entry. For a local AI Studio kit run, switch that line to `gemini/gemini-4-neon` and put `GEMINI_API_KEY` in `../ple/local.env`. For the writeup, run the same harness on at least one other model from the list and compare dev-set scores. Those extra runs are experiments. The submitted `model_api` stays a single model.

## What the repository must contain

The kit looks for `serve.py` at the repository root, because `{src}` in `submission.yaml` is this whole checkout, not a `src/` package folder.

```
serve.py            waits for the kit's connection
harness.py          the model loop
submission.yaml     one google-cloud model, plus the install and start commands
LICENSE             Apache-2.0
requirements.txt    packages installed into the harness box
prompt.py           text the loop sends the model
tools/              wrappers around read, write, exec, and http
artifacts/          created later by eval/run.py, not by hand
```

`artifacts/` must not be written by hand. The commit must pass `uv run python -m kit check` and `uv run python -m kit artifacts`.

`/tmp` and `/home/harness` are not folders in this repo. They appear only inside box 1 while a task is running.

## What we submit on Kaggle

A Writeup of at most 2,000 words, written by us. The harness does not write it. It needs a cover image, three figures, the GitHub URL, and the 40-character commit SHA (`git rev-parse HEAD`).

Stage 1 qualifies the top 100. Judges score the Writeup out of 100:

| Criterion | Points | Evidence |
|---|---|---|
| Insight and failure analysis | 25 | Real dev-set failures, a before-and-after change, and ideas that did not work |
| Engineering reasoning | 25 | One dev task walked through beside how a licensed engineer would do it |
| Cross-model generalizability | 15 | The same harness on at least two models, with a comparison table |
| Efficiency and scaling | 20 | Dev score against cost, and where spending more stops helping |
| Clarity and visuals | 15 | Written for an ML reader, conclusion first, plus the three figures |

The three figures are an architecture diagram, a score-versus-cost plot, and a failure breakdown on the 29 dev tasks.

Stage 2 runs the harness on the 56 hidden tasks. That score, together with cost, decides prizes. The Writeup score does not replace it.

## How a graded run works

Docker starts two boxes. The model is in neither box. It is reached over the API from box 1.

**Box 1 is the program.** This is `serve.py` and `harness.py`. It calls the model, receives the next action, and asks box 2 to carry that action out. It has no drawings and no specs on its own disk. The organizers limit it to 2 CPUs, 4 GB RAM, and a read-only copy of the code. It must listen on `0.0.0.0:$PORT` within 120 seconds.

**Box 2 is the engineering project.** This is one task: the drawings, specs, spreadsheets, and data, plus the shell that can run commands on those files. The tools live here. A read, a write, or a command happens in this box. The graders later look at the files left here.

The loop is dynamic. A fixed script would always open the same files in the same order. Here the model looks at what came back and chooses the next tool. The harness can still steer the direction, for example plan, then write the deliverable, then check it. Each read or command inside those stages is chosen by the model.

The project files are not pasted into the model up front. Before the model reads anything in full, the harness lists the project and searches names and text with regex. It then tells the model a short map, such as “the soil report looks like `/app/specs/soil.pdf`.” The model uses that map, chooses which file to read, and solves from the contents. The full file is sent only after that choice. A search tool stays available too, so the model can look for a file the first regex pass missed. The harness reads that file from box 2 and sends it back. Nothing is trained. Each run, the harness only tells the model which tools exist and which direction to work in.

One turn:

1. `harness.py` sends the task, and anything the model still needs, to the model API.
2. The model replies with an action, such as read `/app/specs/soil.pdf`.
3. Box 1 asks box 2 to do that. The only messages allowed are `exec`, `read_file`, `write_file`, and `http` for the task's local tools.
4. Box 2 returns the file text or command output. Box 1 sends it back to the model.
5. This repeats until the deliverable is saved in box 2 at the exact path in the prompt. The harness then sends `done` before the time limit.

## What each piece is for

This repo is the harness we submit. The other tools stay outside it and are how we run that harness the way the judges will.

| Piece | Where it is | What it does |
|---|---|---|
| This repo | `google-kaggle-competition-1` | The program we write: `submission.yaml`, `serve.py`, `harness.py`, `LICENSE`, and later `artifacts/` |
| Docker Desktop | This Mac, must be open | The engine. The kit asks it to start box 1 (the harness) and box 2 (the project files). We do not write a Dockerfile or build an image by hand |
| uv 0.13.13 | `uv` on the path | Runs the kit's Python with the kit's own dependencies. Kit commands do not use this repo's `.venv` |
| The kit | `../ple` | The organizers' checker, cloned from `google-research/ple`. It is not part of the GitHub entry |
| Harbor 0.20.0 | `harbor` on the path, installed with uv | Runs the 29 dev-task environments. `eval/run.py` calls Harbor. Harbor is not the harness |
| Hugging Face | dataset `google/physical-engineerings-last-exam` | Where the 29 dev tasks are downloaded from. The read token stays in the kit's gitignored `local.env` and is passed with `--env-file`. It is not written in this repo |
| The model | The provider's API | Outside both boxes. `harness.py` calls it. For a local `google-cloud/` run, the kit's model proxy must be up. The judges supply the key themselves when the entry is scored |
| gcloud | Not installed yet | Only for that local proxy. A submitted entry does not contain it |

Confirm Docker before a check:

```bash
docker info
```

All kit commands are run from `../ple` and point at this repo. The kit will not mark a harness ready to submit when the harness lives inside the kit clone.

```bash
cd /Users/venkatsrinivasaraghavan/ple

# build both boxes, call the model, and smoke-test this harness
uv run python -m kit check /Users/venkatsrinivasaraghavan/google-kaggle-competition-1

# score the 29 dev tasks and write artifacts/ here
uv run python eval/run.py /Users/venkatsrinivasaraghavan/google-kaggle-competition-1 --env-file local.env

# confirm artifacts/ matches the harness that produced it
uv run python -m kit artifacts /Users/venkatsrinivasaraghavan/google-kaggle-competition-1
```

`kit check` builds the containers, starts them, and proves the loop can write a file and send `done`. `eval/run.py` is the same machinery on all 29 dev tasks. `kit artifacts` checks the folder those tasks wrote. None of these replace writing the harness.

A local `google-cloud/` model also needs the kit's proxy, billed to a Google Cloud project. See `../ple/docs/models.md`. Start that proxy from the kit folder before `kit check`.

## What we do next

Build the harness in this repo. Do not build a Docker image by hand. After the files below exist, the kit commands above are what start the containers.

1. Pick the one model for `submission.yaml`.
2. Copy a starter from `../ple/sample_submissions/` into this repo (`minimal`, `plan-verify`, or a wrapped agent such as `pi-opus`) and change it. The copy has not been made yet.
3. The harness loop regex-scans the project, sends the model a short file map, calls the model, runs the requested tool in box 2, and repeats until the deliverable is written.
4. Add an Apache-2.0 or MIT `LICENSE`. Put no keys in the repo.
5. Run `kit check`, then `eval/run.py`, then `kit artifacts`.
6. Commit the harness and `artifacts/` together.

`gcloud` and the model proxy are the remaining setup, and only for calling a sponsored model from this Mac. The model choice in step 1 decides when that is needed.
