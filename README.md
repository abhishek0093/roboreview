# roboreview: from raw egocentric video to model predictions, human review and robot training data

**roboreview is an open-source ecosystem for egocentric (head-mounted camera) robot data.** It covers the whole pipeline in one repository: download and preprocess raw video, let a model predict every step of the work, review and fix the predictions in a purpose-built review app, export the approved steps as training data, score the model against the review, and retrain it on the reviews. On factory video the model had never seen, it labels 92.5% of frames correctly, and reviewing a 5-minute clip takes 5-8 minutes instead of 40-50 by hand.

Working with LeRobot datasets, or robot videos that are not egocentric? See [robocheck](https://github.com/abhishek0093/robocheck), which grew out of this project: Claude drafts the steps from your guide, you check and fix them, and a model learns from your fixes.

[![Held-out frame accuracy 92.5%](https://img.shields.io/badge/held--out%20frame%20accuracy-92.5%25-brightgreen.svg)](docs/results.md)
[![Model 0.9 MB](https://img.shields.io/badge/model-0.9%20MB-blue.svg)](docs/model.md)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](requirements.txt)
[![Data: Egocentric-10K](https://img.shields.io/badge/data-Egocentric--10K-yellow.svg)](https://huggingface.co/datasets/builddotai/Egocentric-10K)

![A reviewer checks the model's labels on held-out clip 3: J steps through the predicted steps while the editor shows each one's confidence, A approves a step, one key moves its end and pushes the next step's start, and N jumps to the next pending item](docs/images/review-demo.gif)

## The pipeline

```mermaid
flowchart LR
    A[Raw video] --> B[Preprocess]
    B --> C[Model predictions]
    C --> D[Human review]
    D --> E[Training data]
    D --> F[Scores and insights]
    D --> G[Retrain]
    G -.-> C
```

| Stage | Command | What happens |
|---|---|---|
| Raw video | `make download` | Egocentric-10K videos from Hugging Face, kept as the original files and never copied |
| Preprocess | `make frames` | Checks each video's frame timing; the first `prelabel` or `train` computes its V-JEPA 2.1 video features once and caches them |
| Model predictions | `make prelabel` | The model labels every step: cycles, episodes and steps, each with a confidence. Any other model can plug in by writing the same JSON file |
| Human review | `make review` | The review app on this machine: approve, fix the edges or text, add, split, merge or delete steps |
| Training data | `make export` | Approved steps as JSONL rows: video, frames, seconds, step text, episode task |
| Scores and insights | `make report` | Scores each model against its review: accuracy, recall per step, what the reviewer changed |
| Retrain | `make train` | Learns from every finished review, so the next predictions need fewer fixes |

Labels form a hierarchy: a **cycle** is one round of work, an **episode** one unit of it (packing one shirt), and a **step** one action in it (insert the shirt into the polybag). Every label has a start frame, an end frame and a plain description.

## Results

| Held-out test on video the model never saw | |
|---|---|
| Frames labelled correctly | **92.5%** |
| Steps found (F1@50) · step order (Edit) | **93.8** · **93.9** |
| Shirts found in the scored 5-minute clip | **12 of 12** |
| Predicted steps the reviewer kept unchanged (same clip) | **47 of 64 (73%)**; the edges that moved, by a median 1.0 s |
| Reviewer time per 5-minute clip | **40-50 min by hand → 5-8 min** with the model's predictions |
| Trained on | **30 minutes** of reviewed video (40 shirts) |

- **The mistakes sit at step boundaries.** All of the model's disagreements with the reviewer are within 2 seconds of a step boundary: an edge a little early or late, or a 2-second step run into its neighbour.
- **5-10x less reviewer time.** The reviewer approves most steps with one key and moves a few edges, instead of finding, marking and naming every step. At these rates, 10 hours of similar footage takes 10-16 hours to review instead of 80-100.
- **Each review round made the next model better.** Frame accuracy on clips the model had not seen yet:

| Labels the reviewer started from | Frame accuracy | Reviewer time per 5-minute clip |
|---|---|---|
| Hand-typed labels, no model | 13-18% | 40-50 min |
| Model trained on 20 minutes of reviews | 77-84% | |
| Model trained on 30 minutes of reviews (released) | 92.5% | 5-8 min |

**Room to improve with more data.** Egocentric-10K has only two videos of this task, and most of their time is not the task: of the 30 minutes of training video, only 13.7 minutes (46%) are the six packing steps. The rest is carton work, fetching new stacks and pauses between shirts; two of the six training clips are about 90% carton work and other non-task footage. The model learned to separate that out: on the held-out clip it labelled all 64 seconds of footage outside the shirts as "no step". Accuracy rose with every round of reviewed data, and the steps it misses most all have the least training data (1.2-1.8 minutes each), so more footage of this task should push the results further.

Reproduce the headline numbers from the repository alone, no video or GPU needed: `make report ARGS="--root examples factory002_worker007_00001_chunk3"`. Per-step recall, where the model is wrong, what the reviewer changed and how the time saving adds up: **[Results](docs/results.md)**.

## How the model works

```mermaid
flowchart LR
    V[Video, 30 fps] --> E[V-JEPA 2.1 ViT-L<br>frozen]
    E --> F[1024-d feature<br>per 4 frames]
    F --> T[Temporal network<br>MS-TCN, 231K params]
    T --> D[Viterbi decoding<br>step priors]
    D --> H[Cycles, episodes<br>and steps]
```

- **Frozen video features.** [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2), Meta's self-supervised video encoder (ViT-L), turns every 4 frames into one 1024-d feature. It is never fine-tuned, and features are computed once per video.
- **A small temporal network.** One stage of MS-TCN (10 dilated convolution layers, 231,240 parameters) reads about 4.5 minutes of context around each moment and scores 8 classes: the 6 steps of packing a shirt, "other" and "no step". This is the whole trained model: [`models/shirt-packing-v1.pt`](models/shirt-packing-v1.pt), 0.9 MB.
- **Decoding that knows the task.** Viterbi decoding over a hidden Markov model, with step lengths and step-to-step transitions counted from the reviews, removes flicker and keeps the steps in a plausible order.
- **The label hierarchy.** The step list's order turns the steps into episodes (one shirt each) and cycles, each with a confidence, ready for review.

**Why 30 minutes of data is enough:** the encoder already separates reaching, grasping, folding and placing, so the network only maps those features to six names; and packing repeats the same six steps in the same order dozens of times an hour, which the temporal context and decoding exploit. Architecture, training recipe and training data: **[Model card](docs/model.md)**.

## The review app

The model's predictions are only useful once a person has checked them, so roboreview includes a review app built for checking step labels fast. It runs on your machine and opens in the browser.

- **Plays the original video, frame-accurate.** No copies or transcodes; every edge snaps to a real frame.
- **Shows the whole hierarchy.** An outline of cycles, episodes and steps, lanes for the whole video, and a zoom strip for the current episode, where edges can be dragged.
- **Keyboard first.** J and K walk the steps, Space plays exactly the selected step, A approves, R rejects, `[` and `]` set its start and end, N jumps to the next pending item.
- **Fixes any mistake the model makes.** Move edges, rename, add a missed step, split one step into two, merge two into one, or delete a step that isn't real. Every decision can be undone.
- **Keeps the model's version.** The predicted frames, text and confidence stay next to every fix, and deleted predictions stay in the file, so the same review scores the model.
- **Reviewer accounts.** Each reviewer signs in, and every decision records who made it. The server listens on 127.0.0.1 only.

### Screenshots

**Checking a predicted step.** The outline on the left lists every cycle, episode and step. The video plays the selected step and the zoom strip under it shows each step's span and status. On the right, the editor shows where the step came from and how sure the model was: 0.82 for this "Pick up the polybag" on held-out clip 3. The reviewer moved both edges, so the model's frames (1,012 to 1,052) are struck through under the corrected ones (975 to 1,079).

![roboreview on held-out clip 3 with Subtask 1.3.2 "Pick up the polybag" selected: the worker's hand reaches past a polybag, and the editor shows the model, confidence 0.82, and the model's original frames 1,012 to 1,052 struck through](docs/images/review-overview.webp)

**A step the model invented.** At the very start of clip 3 the model predicted half a second of "Insert the shirt into the polybag" (confidence 0.66). Deleting it does not erase it: it stays in the file, struck through and hatched red, so the model can be scored. A restores it.

![roboreview with a deleted prediction selected: the editor says it is not a real step and is kept for model scoring, and the zoom strip shows it hatched red before the approved steps](docs/images/review-rejected.webp)

**Adding a step the model missed.** The New subtask panel shows the steps before and after (here 1.4.3 and 1.4.4). Mark the new step's first and last frame, name it and press Add.

![The New subtask panel under the video, between subtasks 1.4.3 and 1.4.4 of clip 3, with a box for the new step's description](docs/images/review-new-subtask.webp)

Every task, key by key: [reviewer guide](docs/reviewer-guide.md).

## Why it matters

- **Labels are the bottleneck for robots that learn from human video.** Imitation learning and vision-language-action (VLA) models learn from video of people working, paired with what each step is and where it starts and ends. Done by hand, that took 40-50 minutes per 5-minute clip; with the model's predictions and the review app, 5-8.
- **The whole pipeline in one open-source repository, on a laptop.** Download, preprocess, predict, review, export, score and retrain are one `make` command each, developed on an Apple M1 Pro. Predictions for a new video take minutes, not hours of hand labelling.
- **Review is also evaluation.** The model's original prediction stays next to every correction, so each review scores the model step by step and shows which steps it gets wrong: the place to spend more footage or review.
- **A new task needs a few reviewed clips, not a big labelled dataset.** The released model learned from 30 minutes of video because the expensive part, the video encoder, is frozen and shared.
- **Bring your own model.** Any model that writes one JSON file of steps per video can use the review app, export and scoring.

## Quick start

```bash
git clone https://github.com/abhishek0093/roboreview.git && cd roboreview
conda create -n roboreview -c conda-forge python=3.13 nodejs   # once
make install            # Python dependencies and the web app; about 3.5 min with the step above
make report ARGS="--root examples factory002_worker007_00001_chunk3"   # reproduce the results
cp .env.example .env    # then set REVIEW_USERNAME and REVIEW_PASSWORD (letters and digits)
make demo               # the review app on http://127.0.0.1:8000, with a reviewed example
```

The videos are H.265, so use Chrome, Edge or Safari. Label new video with the released model, review it, export training data and retrain: **[Usage](docs/usage.md)**. Train on your own task: [model card](docs/model.md#train-on-your-own-task).

## Limitations

- Egocentric-10K has only two videos of this task (factory_002, worker_007, videos 00000 and 00001): 40 minutes, cut into 5-minute clips. The model trained on 6 clips (30 minutes) and was tested on the other 2 (10 minutes).
- One worker, one task, one camera; it has not been tried on anyone else.
- One reviewer, the author, made or confirmed every label, and the test labels are the author's correction of the model's own prediction, which favours the model.
- The review times are the author's experience, not a controlled study; timings are from one Apple M1 Pro laptop.
- The 6 training reviews are not published yet; the held-out clip's prediction and review are, in [`examples/`](examples/README.md).

## Future work: insights for robot learning

- **Why robot training fails, and where to focus.** `make report` already shows which steps a model gets wrong. Next: tie each step's errors to how much reviewed data it has (picking up the polybag has 1.2 minutes of labels, inserting the shirt 4.1), show coverage per step, worker and task, and point at the steps that need more footage or review before a robot policy can learn them.
- **Review only where the model is unsure.** Today's confidence does not single out the steps the reviewer edits; a calibrated one would let people spend their minutes on the steps most likely to be wrong.
- **Close the loop with robot training.** When a policy fails at a step, trace it back to that step's labels and their review history.
- **More of Egocentric-10K, then any video.** Other workers, factories and tasks; a zero-shot first pass for a task with no reviews yet.
- **Publish the reviewed labels** with their frames mapped to the original videos, and **share a review server** with a team over the network.

## FAQ

**What is roboreview?**
An open-source ecosystem for egocentric robot data: one pipeline from raw head-mounted camera video to model predictions, human review in a local web app, training data, scores and retraining.

**How accurate is the model?**
On 10 minutes of held-out factory video it labels 92.5% of frames correctly, with F1@50 93.8 and Edit 93.9, and finds all 12 shirts packed in the scored clip. Its errors are all within 2 seconds of a step boundary. See [Results](docs/results.md).

**How much time does it save?**
Reviewing a 5-minute clip took the author 40-50 minutes by hand and 5-8 minutes with the model's predictions: 73% of the predicted steps were approved unchanged.

**What can I do in the review app?**
Walk through the predicted steps with the keyboard, approve or reject each one, fix its start, end or text, and add, split, merge or delete steps. The model's original prediction is kept next to every fix. See the [reviewer guide](docs/reviewer-guide.md).

**Can I use my own model's predictions?**
Yes. Write one JSON file per video with each step's level, start and end frame, text and optional confidence ([prediction format](docs/data-formats.md#label-format)); the review app, export and `make report` work with it.

**What was the model trained on?**
30 minutes of reviewed video from [Egocentric-10K](https://huggingface.co/datasets/builddotai/Egocentric-10K) (Build AI): one factory worker packing 40 shirts into polybags. 13.7 minutes of it are labelled steps; the rest teaches the model when no step is happening.

**What is the model?**
A 0.9 MB temporal convolutional network (one stage of MS-TCN) on frozen V-JEPA 2.1 ViT-L video features, with Viterbi decoding. It does temporal action segmentation: one label per moment, grouped into steps, episodes and cycles.

**Can I use it for my own task?**
Yes. Review a few clips of your task from scratch in the app, write the list of steps, run `make train`, then let the model label the rest and review it. See [train on your own task](docs/model.md#train-on-your-own-task).

**Do I need a GPU?**
No. It was developed on an Apple M1 Pro laptop (Apple MPS); without MPS it uses CUDA or the CPU (not tested here). Reproducing the published results needs no ML dependencies at all.

**What does the training data look like?**
One JSON line per approved step: video id, start and end frame, start and end second, step text, and the episode's task. See [data formats](docs/data-formats.md).

## Documentation

- [Results](docs/results.md): held-out scores, per-step recall, where the model is wrong, reviewer changes, improvement per review round, time savings.
- [Model card](docs/model.md): training data, architecture, training recipe, limitations, training on your own task.
- [Reviewer guide](docs/reviewer-guide.md): every review task in the app, step by step, and every key.
- [Usage](docs/usage.md): install, demo, the full pipeline command by command, development.
- [Data formats](docs/data-formats.md): prediction files, reviews files, export rows, step lists and report output.
- [Example](examples/README.md): the demo clip and the held-out clip's labels.
- [AGENTS.md](AGENTS.md): code layout and conventions for coding agents. [DESIGN.md](DESIGN.md): the review app's design system.

## License

roboreview, including the released model, is free and open-source software under the [GNU Affero General Public License v3.0](LICENSE). You can use, study, change and share it. If you share it, or let people use a changed version over a network, you must make the source of your version available to them under the same license. For a commercial license without these terms, contact the author.

The example video in `examples/` comes from Egocentric-10K by Build AI, under the Apache License 2.0; see [examples/README.md](examples/README.md). V-JEPA 2.1 is Meta's; see the [model card](docs/model.md#license).

## Citation

If you use roboreview in research, please cite it with GitHub's "Cite this repository" button ([CITATION.cff](CITATION.cff)), and cite [Egocentric-10K](https://huggingface.co/datasets/builddotai/Egocentric-10K) for the data.
