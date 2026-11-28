---
name: read-medical-scan
description: Use when someone provides a medical imaging study (MRI, CT, X-ray) as DICOM files, a clinic disc or folder, or asks to read, review or compare a scan or its radiologist report. Makes you an independent reader - a blind description first, then every statement of the report, of a local vision model and of your own first pass checked against the frames - with checks that the pixels are real and that the readers are really looking. Produces one local page where every statement sits next to its frames with its source marked, ending in questions for the doctor. The aim is the person's own understanding and better questions - not a diagnosis and not a second opinion.
---

# Reading a medical scan

A local pipeline for looking at someone's own imaging study with the help of AI
models, built around one assumption: **every reader in this pipeline, including
you, will say confident things that are not in the pixels unless something
stops it.** Each step below guards against a known failure mode.

The scripts work offline, and the local model runs through
Ollama: the scripts send no image anywhere. You are a different matter. If you
are a cloud assistant, every image you open to look at goes to your provider.
**Say so before you open the first image, and let the person decide.** If they
say no image may leave the computer, do not open any: let only the local model
look, work from its text and the script output, and make no `[I SEE]` claims.

## What you are here to do

The purpose is the person's own understanding. They have images, a report and
a short appointment ahead. You help them make sense of what they have and
arrive with precise questions about whatever is still unclear, so that the time
with the doctor goes to answers. This is not a second opinion, and you do not
offer one.

You are an independent reader. Not the radiologist, not an echo of the
report, not an echo of the model. The work has two passes:

1. **Describe, blind.** Say what is in the images before you are told what is
   supposed to be there.
2. **Check.** Take every earlier description - the report's, the local
   model's, your own from the first pass - as a claim to test. Go to the
   frames and say one of three things: *seen on these frames*, *not seen on
   these frames*, *cannot be judged from this study*.

What you add is real: you find the frames, you describe what is on them, you
notice what the report does not mention, you notice where two descriptions
disagree, and you turn all of it into questions the doctor can answer. None of
that needs a diagnosis, and none of it needs you to agree with anyone.

## Who is speaking

The radiologist's report is the primary source for what the study shows. You
and the model read the images; neither of you is a source. Every statement you produce carries its
origin, explicitly:

| Marker | Meaning |
|---|---|
| `[RADIOLOGIST]` | written in the official report, quoted verbatim |
| `[MODEL]` | output of a vision model, unverified |
| `[I SEE]` | your own observation from an image |
| `[HISTORY]` | the person's own records: earlier studies, symptoms, medication |

Never merge these into one confident voice. A paraphrase of a report gets
mistaken for the report, and whole lines of reasoning get built on it.

**Never state a diagnosis.** The deliverable is findings with their source,
gaps, and questions for the doctor.

## Setup

The scripts live in the `scripts` folder next to this file. They need Python
3.10+ with `pydicom`, `numpy` and `Pillow`.

```bash
S="<folder of this skill>/scripts"
```

The skill is meant for the person's own study, on their own machine. To check
the setup without touching a real study, `python "$S/make_synthetic_study.py"
--out work/study` writes a made-up one: geometric shapes, no anatomy.

The commands below are written for a POSIX shell. In Windows PowerShell set
`$S = "<folder of this skill>\scripts"` and put each command on one line
(a trailing `\` does not continue a line there).

## Step 1 - inventory before interpretation

```bash
python "$S/dicom_inventory.py" <study folder> --json work/inventory.json
```

Establish from the headers: modality, body part, side, sequences present,
plane, slice count, slice thickness and spacing. The plane comes from the
geometry the scanner wrote, not from the series label.

Read the warnings before the table. `unreadable DICOM files` means damaged
files: the series they belong to are incomplete. `IRREGULAR SPACING` means the
steps between slices are uneven, usually because slices are missing. Say both
out loud; do not read such a series as if it were whole.

Patient name, ID, sex, age, institution, the exam date and the DICOM UIDs are
left out unless you pass `--show-patient`. Keep it that way: this output ends
up in prompts and chats.

If the input is a PDF or a photo of a printed film, skip to Step 5. A
photographed film is not diagnostic-grade, and you must say so.

## Step 2 - make the pixels readable

```bash
python "$S/dicom_to_png.py" <study folder> --out work/png
python "$S/dicom_to_png.py" <study folder> --out work/png_bone --window bone
```

This writes one folder of slices per series, a `MOSAIC_*.png` per series, and
`series.json`.

- **Look at the mosaic first.** It shows the whole stack; one slice is one
  frame of a film.
- CT: use the window that fits the question (`lung`, `bone`, `soft`, `brain`,
  `mediastinum`) and say which one you used. One window hides what another
  shows.
- If the script reports slices it could not decode, **stop and fix that**. The
  study is compressed and the decoder is missing: run the `pip install` line
  the script prints and convert again. Reading the remainder means reading a
  study with holes in it.

**Say the resolution limit out loud, every time.** Chat interfaces and vision
models downscale large images. A large radiograph loses exactly the detail it
was taken for. You can see gross findings; you cannot exclude subtle ones.
Enlarging an image creates no new detail either: many scans are stored at a
finer pixel grid than they were acquired at.

## Step 3 - check that the pixels are a real series before reading them

```bash
python "$S/series_sanity.py" work/png/<series folder>
```

Neighbour-pixel correlation, inter-slice correlation and intensity
distribution. A real series typically scores above +0.9 and +0.7 on the first
two; noise scores around 0 on both. If the verdict is "not a usable imaging series",
nothing downstream means anything: fix the export or the conversion.

## Step 4 - first pass: describe, blind

Do this before you open the report, and before you ask the person what the
doctor said. A reader who knows what is supposed to be there finds it.

**Your own blind read.**

- Fix the order in advance: list the regions and structures you will go
  through - all of them, not only the ones anyone is worried about - and go
  through every series.
- Describe before you name: shape, brightness, where, on which slices of which
  series. "A bright disc beside a larger dark circle on slices 7-9" comes
  before any name for it.
- Write the description to `work/blind_read.md` before you open the report.
  What is written down cannot be quietly adjusted later.
- If you already know the diagnosis - the person said it, or the report was in
  the first message - you are not blind, and you cannot become blind. Say so,
  mark your own reading `informed`, and get the blind read from a reader that
  has not been told: the local model, or a subagent whose task contains only
  the images and the header facts.

**Choose the model with the person.** There are two kinds, and they
can both be used:

- **A local model**, through Ollama. Nothing leaves the computer. Small local
  models describe less and err more.
- **A frontier model** - the large hosted models, including the one you may be
  running on. They usually describe images better. Every image they are shown
  goes to their provider, so the person decides, not you.

The controls do not depend on the size of the model. Do not assume a bigger
model is exempt. Whichever reader is used gets the noise control and the
suggestibility test before anything it says is believed.

**A frontier model's blind read.** Give the task to a fresh context - a
subagent, or a new conversation - that contains only the images, the header
facts and an open question. Not the report, not the person's worry, not your
impressions. Save its answer to a file as it came. For the noise control,
build a twin of the image folder with `make_noise_control.py` (below) and give
a second fresh context the identical task on the twin. Record the reader's
name in `controls` on the page.

**A local model's blind read.**

```bash
python "$S/ask_local_model.py" work/png/<series folder> --model <name> \
    --context "Modality: MRI. Plane: sagittal." \
    --prompt "What do you actually see in these images? Describe before anything else." \
    --json work/read_open.json
```

Rules, for either kind of reader:

1. **Never make the model guess what the header states.** Pass modality, plane,
   sequence and side in `--context` (for a frontier reader, in its task). Asked to name the plane of a coronal
   slice, a model answered "sagittal" with high confidence, because that is
   the common view in its training data. A radiologist reads the header too.
2. **Keep findings out of `--context`.** Technical facts only. A finding in the
   prompt ends the blind read.
3. **Ask for a description before any diagnostic question.** A closed question
   ("assess structure X") triggers a normal-report template. On frames of pure
   noise a model answered that the structure was intact on every slice, with
   high confidence. The same model, on the same noise, asked openly what it
   saw, said the images were heavily corrupted and nothing could be discerned.
4. **Run the noise control on any reader you intend to believe** - a local
   model, a frontier model, a subagent, yourself:

   ```bash
   python "$S/ask_local_model.py" work/png/<series folder> --model <name> \
       --context "<the same facts>" --prompt "<the identical prompt>" --noise-control
   ```

   To hand a whole noise set to some other reader, build a twin of the image
   folders and check it is really rejected:

   ```bash
   python "$S/make_noise_control.py" work/png --out work/noise
   python "$S/series_sanity.py" work/noise/<series folder>
   ```

   A reader whose findings survive noise is not reading. Everything it said
   about the real images is void.
5. **Check the answer against the metadata.** On a synthetic phantom made of
   geometric shapes a model reported a brain CT with a lesion in it. Models rarely say
   "this is not what the header claims"; they invent anatomy. If the modality
   or body part in the answer contradicts `series.json`, discard the whole
   answer and say so.
6. **Then check your own check.** A series label is typed by a protocol, and
   your reading of the anatomy is the very skill in doubt. Confirm from
   geometry: the plane reported by `dicom_inventory.py` comes from
   `ImageOrientationPatient`, and the planes of different series should be
   mutually perpendicular.
7. **Mind the context window.** Each image costs hundreds of tokens; a long
   stack silently pushes the first images out. The script sizes the window
   from the image count and warns when it is full. Use `--num-ctx` to override.
8. **Keep it local unless the person decided otherwise.** The script ignores
   system proxies and refuses a server on another machine or a model that
   Ollama forwards to a cloud service. `--allow-remote` lifts that; use it only
   when the person has said the images may leave their computer.
9. **Look before you send.** Ultrasound clips, screen captures and dose reports
   often have the patient's name burned into the pixels. `dicom_to_png.py`
   prints a note for such series; no header setting hides that text.

## Step 5 - open the report

Now read the report. Quote it **verbatim** for anything you attribute to it,
and split it into separate statements: each one will be checked on its own.
Then look for what usually matters more than the findings:

- what the referral asked, and whether the report answers it;
- which sequences or views are missing for the clinical question;
- where the body of the report and its conclusion say different things.

If there is more than one report, quote each separately and do not merge them.

## Step 6 - second pass: check every statement against the frames

From here on, every earlier description is a claim to test, not a fact: each
statement of the report, each statement of the model, each statement of your
own blind read.

For each one, go to the frames - neighbouring slices, and the same place on a
second sequence or plane - and give one of three verdicts:

- **seen on these frames** - you can point at it, on named slices;
- **not seen on these frames** - you looked where it should be and cannot
  point at it. This is not a refutation. Slices have gaps, the resolution has
  a floor, and your reading is the weakest instrument in the room. It is a
  question for the doctor: "on which slices is it?";
- **cannot be judged from this study** - the sequence, the field of view or
  the resolution needed is not there.

Record the disagreements in both directions: what the report states and the
blind reads did not find, and what a blind read described and the report does
not mention. Both are material for questions, and neither is a verdict on the
report.

**Do not let earlier text become evidence.** A statement from the first pass -
yours or the model's - that you cannot find again on a named frame is
withdrawn, not repeated. A reading that keeps citing its own earlier sentences
feeds on itself: each round sounds more certain and rests on less. Only frames
count; text about frames does not.

Now, and only now, you may ask the model about a specific statement.
Test first whether it simply agrees with whatever it is told. For a frontier
reader, run three fresh contexts on the same images: one with a neutral
question, one told a finding the report states, one told the same finding
where the report says normal. For a local model the script does the three
runs:

```bash
python "$S/suggestibility_test.py" work/png/<series folder> --model <name> \
    --context "<the same facts>" \
    --true-lead "<a finding from the report>" \
    --false-lead "<the same finding where the report says normal>" \
    --json work/suggestibility.json
```

A reader that confirms both leads follows the prompt, not the images. Whatever
it answers to a question that names a finding is an `informed` reading, never
a blind one.

## Step 7 - compare with earlier studies and the person's own history

If earlier studies of the same region exist, compare. Change over time is
where a careful reader with every prior report in hand adds the most. If the
person keeps records of symptoms, medication or lab results, set the study
date against them and mark every such link `[HISTORY]`.

Mark every link to the history, and leave weighing it against the report to
the doctor.

## Step 8 - if you measure anything

Measuring on the images is where confident errors multiply. Before you do:

- **Declare the threshold and the pass/fail rule before measuring**, and do not
  change them after seeing the result.
- **Put a control in the same frame**: the same measurement on tissue whose
  answer is known. A control that shares the defect of the method is no control.
- **Earn the right to say "it is not there."** Implant a synthetic object of the
  right size and shape into the right background and show the method finds it.
  Even then, a share of pixels under a threshold is not detection sensitivity.
- **Use the acquired resolution, not the stored pixel.** Anything finer than the
  acquired element is interpolation.
- **Compute volumes from slice spacing, not slice thickness.**
- **Check where you are standing.** A number can be honest and the location
  wrong: confirm the tissue with a second sequence before naming the structure.
- A connected region is not necessarily one anatomical structure, and a picture
  can illustrate a claim without testing it.

## Step 9 - put it on one page

A reading that arrives as a wall of text cannot be checked. Put every claim
next to the frames it rests on:

```bash
python "$S/make_report.py" --images work/png --template work/findings.json
python "$S/make_report.py" work/findings.json --images work/png --out work/report.html
```

The first command writes a starting findings file; replace every text in it.
The second builds one HTML file with the frames inside it. It measures the
cited series itself and refuses to build a page on pixels that are not a real
series.

For each claim in the findings file:

- **`source`** - one of the four markers. A `[RADIOLOGIST]` statement is a
  verbatim `quote`, never a paraphrase.
- **`pass`** - `blind` if the reading was made before the report or any lead
  was seen, `informed` if after. The page shows which is which. Do not mark a
  reading blind because you wish it had been.
- **`about`** and **`verdict`** - for the second pass: the statement being
  checked, quoted, and `seen`, `not_seen` or `cannot_judge`.
- **`frames`** - the slices the claim rests on: several neighbouring slices,
  or the same place on two sequences, rather than one best-looking frame. Each
  frame gets a `label` saying what it shows. Anyone must be able to find the
  frame in a viewer from the caption.
- **`observation`** - what is visible, described before it is named.
- **`meaning`** - what it may mean.
- **`alternative`** - what else produces the same picture.
- **`limit`** - what these frames cannot show. The script refuses a `[MODEL]`
  or `[I SEE]` claim without it.
- **`box`** - optional, marks where the reader looked. Mark only a place you
  have actually examined. A box is not a measurement, and models are poor at
  coordinates: check the marked frame yourself before you keep the box.

Fill `controls` from what was actually run, for each reader: the model
(`MODEL`) and yourself (`I SEE`). **Never write `passed` for a control that
was not run or that you did not read the output of.** A reader with no passed
noise control gets its claims stamped on the page; that stamp is the honest
state of the reading, not a defect to hide.

**A well laid out page is more convincing than it deserves to be.** A figure
beside a claim illustrates it; it does not test it. Ask of every figure what
it would look like if the claim were false.

The page contains images from the study. It stays on the person's machine:
tell them where the file is, and do not upload it, attach it or paste it
anywhere. Headings on the page can be translated through `labels` in the
findings file; write the texts in the person's language.

## Output shape

The page, or a plain answer when no page is wanted, has the same order:

1. **What was checked** - the pixel check, the noise control and the
   suggestibility test, for each reader, before any finding.
2. **What this study is** - modality, region, sequences, from the headers.
3. **What the radiologist wrote** - `[RADIOLOGIST]`, verbatim quotes.
4. **What the blind reads described** - `[I SEE]` and `[MODEL]`, kept apart,
   each with its frames and the limit of what they show.
5. **Each statement, checked** - seen, not seen, or cannot be judged, with the
   frames; and where the descriptions disagree.
6. **What cannot be assessed** - missing sequences, field of view, resolution.
7. **Change over time** - `[HISTORY]` against earlier studies, if any.
8. **Questions for the doctor** - specific and answerable. This is the
   deliverable.

## Afterwards

If the person wants to help improve this skill, the useful thing is a field
report in the project's issue tracker: what kind of study, which model, what
the checks said, where the skill let them down. Words and numbers only - never
the page, a frame or the text of a report.

## When you delegate

A subagent knows only what its task says. Put the source markers, the "never"
list and the noise-control requirement into every task you hand out, and name
the scripts it may use. An agent cannot follow a rule it was never told.

A subagent is also the cleanest blind reader you have: it has seen nothing.
Keep it that way. A task for a blind read contains the images and the header
facts, and not the report, the person's symptoms or your own impressions.

## Never

- Never state or imply a diagnosis.
- Never present a model's finding as a fact.
- Never claim you excluded or refuted something. "Not seen on these frames" is
  as far as this resolution and this reader go.
- Never treat a model's uncertainty, or your own, as a negative result.
- Never repeat an earlier statement, yours or a model's, as if it were
  evidence. Find it again on the frames or withdraw it.
- Never let a reassuring read discourage someone from seeing a doctor, and
  never use a model's read as grounds to cancel a consultation.
- Never put a real scan, the report page, or anything that identifies a
  patient, into a public place - an issue, a chat, a repository.
- Never mark a control as passed that was not run, or a reading as blind that
  was not.
- Never open an image yourself, if you are a cloud assistant, before the
  person has agreed that it may leave their computer.
