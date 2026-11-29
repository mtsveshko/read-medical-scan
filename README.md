# read-medical-scan

Where to start if you want to talk to an AI model about your own medical
imaging study - MRI, CT, X-ray - without being fooled by it.

You have a disc or a folder from the clinic, and a model you would like to ask
about it. This repository is the first step: a skill - plain instructions that
Claude, ChatGPT or any other assistant can follow, and so can a person - plus
the small scripts it relies on. The skill does not make a model read scans
well. It makes it hard for a model, an assistant or you to say something
confident that is not in the pixels.

**What it is for.** To make sense of what you already have - the images and
the report - form your own picture of it, and arrive at the appointment with
specific questions about whatever is still unclear, so that the short time
with the doctor goes to answers. It is not a second opinion.

**Use at your own risk.** Not a medical device, not clinically validated,
not medical advice. It does not replace a radiologist or your doctor.

## Start with your own scan

You need Python 3.10 or newer and three libraries:
`pip install -r requirements.txt`.

**With an assistant that can run commands on your computer.** The folder
`skills/read-medical-scan` is a skill in the open Agent Skills format: one
`SKILL.md` and a `scripts` folder. Put it where your assistant looks for
skills - for Claude Code that is `~/.claude/skills/` (all projects) or
`.claude/skills/` (one project); for other assistants see their own
documentation. Then point the assistant at the folder from the clinic and ask
it to read the scan. It goes through the steps below and leaves you one page
to open in a browser.

**With any other assistant, or by hand.** The instructions in
[SKILL.md](skills/read-medical-scan/SKILL.md) are plain text: give the file to
your assistant, or use it as a checklist yourself. The first three commands
need no model at all:

```bash
python skills/read-medical-scan/scripts/dicom_inventory.py <study folder>
python skills/read-medical-scan/scripts/dicom_to_png.py <study folder> --out work/png
python skills/read-medical-scan/scripts/series_sanity.py work/png/<series folder>
```

They tell you what is on the disc, turn it into images you can look at, and
check that the pixels are a real series and not noise or a broken export. Clinic exports are often compressed: if
`dicom_to_png.py` says it could not decode slices, run the `pip install` line
it prints and repeat the command.

Then ask a model (see below), and put the reading on a page:

```bash
python skills/read-medical-scan/scripts/make_report.py --images work/png --template work/findings.json
python skills/read-medical-scan/scripts/make_report.py work/findings.json --images work/png --out work/report.html
```

The first line writes a starting findings file; you or your agent replace the
texts in it. The second builds the page.

## What you get

One HTML file on your own machine, to read yourself and to take to your
doctor:

- **The checks come first**: whether the pixels are a real series, what the
  model did when it was shown noise instead of your images, and whether it
  simply agrees with whatever it is told.
- **Every claim sits next to the frames it rests on.** Each frame is captioned
  with what it shows and which slice of which series it is, so anyone can find
  it in a viewer.
- **Every claim says who is speaking** - the radiologist's report, a model, the
  assistant's own observation, your own records - and whether it was made
  blind or after reading the report. It is laid out as observation, what it
  may mean, what else could explain it, and where the conclusion stops.
- **Every statement of the report is checked against the frames**: seen on
  these frames, not seen on these frames, or cannot be judged from this study.
- **It ends in questions for the doctor.**

A well laid out page is more convincing than it deserves to be. A claim from a
reader that was not checked against noise is stamped as unchecked, and a
reading with no stated limit is refused.

The page contains images from your study. It never leaves your machine unless
you send it somewhere.

## Where your images go

The scripts send nothing anywhere, and the local model runs on your
own computer. The assistant is a different matter. If you use a cloud
assistant and it opens one of your images to look at it, that image goes to
its provider. That is your decision to make: the skill tells the assistant to
say so before it opens the first image. If you are fine with that, a frontier
model can do the reading. If no image may leave your computer, let
only the local model look, and have the assistant work from the text the
scripts and the local model produce.

## What the skill does

1. **Inventory** - lists what is actually on the disc: series, planes, slice
   counts, spacing. Headers only; patient identity, exam date and identifiers
   are hidden by default.
2. **Readable images** - converts DICOM to correctly windowed PNGs, in
   anatomical order, with one overview sheet per series.
3. **A check that the pixels are real** - three numbers that tell a real
   series from noise or a broken export, before anyone interprets anything.
4. **A blind first pass** - the assistant and a local model (through Ollama)
   describe what is in the images before either is told what is supposed to
   be there. Header facts supplied, an open question, a noise control.
5. **The report** - opened only now, quoted verbatim and split into separate
   statements.
6. **A second pass** - every statement of the report, of the model and of the
   assistant's own first pass is checked against the frames: seen, not seen,
   or cannot be judged. A suggestibility test before the model's agreement
   counts for anything.
7. **Comparison** with earlier studies and the person's own records, if any.
8. **Rules for measuring**, if anything is measured on the images.
9. **The page** - every statement with its source and its frames, ending in
   questions for the doctor.

It is written never to produce a diagnosis. An assistant can still slip; the
source markers and the stated limits are there to make that visible.

## What it helps you avoid

| Problem | What it looks like | What guards against it |
|---|---|---|
| A model describes anatomy that is not there | On frames of white noise a medical vision model reported the structure intact on every slice, with high confidence. | Noise control |
| A closed question triggers a report template | The same model on the same noise, asked openly what it saw, said the images were corrupted. | Open description first |
| A confident wrong plane or organ | "Sagittal" for a coronal slice; a brain reported on a synthetic phantom. | Header facts in the prompt; answer checked against metadata |
| Agreement with any suggestion | A model that confirms every lead is following the prompt. | Suggestibility test |
| Slices lost or shuffled on the way in | A compressed export can lose every slice silently; sorting by Z scrambles non-axial series; exports often hold the study twice. | Conversion that counts, sorts by geometry and deduplicates |
| The first images silently drop out of the prompt | A long stack overflows the context window with no error. | Window sized from the image count, with a warning |
| Honest numbers in the wrong place | A model can measure real numbers on the wrong tissue. | Rules for measuring |
| "It is not there" | A threshold metric is easily read as detection sensitivity. | Thresholds declared in advance; never claim an exclusion |
| One confident voice | A paraphrase of a report gets taken for the report. | Source markers on every statement |
| A reader that finds what it was told to find | A reader given the report first describes the report. | Blind description written down before the report is opened |
| A reading that feeds on itself | Earlier sentences get cited as evidence; each round sounds more certain and rests on less. | Every earlier statement is found again on the frames or withdrawn |
| A handsome page believed too easily | A figure beside every claim makes a reading look settled. Layout adds persuasion, not evidence. | Checks first on the page; a limit on every claim |

The full list, with details: [docs/pitfalls.md](docs/pitfalls.md).

## Asking a model

You choose who looks at the images, and you can use both:

- **A frontier model** - one of the large hosted models, such as the one
  behind your assistant. They usually describe images better. Every image
  they are shown goes to their provider. The skill has the assistant hand the
  images to a fresh conversation that knows nothing about your case, ask an
  open question, and repeat the same task on noise.
- **A local model** on your own computer. Nothing leaves it. Small local
  models describe less and err more.

The checks are the same for both. Do not assume a bigger model is exempt:
nothing in this repository has measured one yet.

For a local model, install [Ollama](https://ollama.com) and a vision model,
then:

```bash
python skills/read-medical-scan/scripts/ask_local_model.py work/png/<series folder> --model <name> --context "- Modality: MRI, plane: sagittal" --prompt "What do you actually see in these images?"
python skills/read-medical-scan/scripts/ask_local_model.py work/png/<series folder> --model <name> --context "- Modality: MRI, plane: sagittal" --prompt "What do you actually see in these images?" --noise-control
```

Run the second line - the same question on noise - for every model you intend
to believe. Then test whether it simply agrees with whatever it is told:

```bash
python skills/read-medical-scan/scripts/suggestibility_test.py work/png/<series folder> --model <name> --true-lead "<something the report says is there>" --false-lead "<the same thing where the report says normal>" --json work/suggestibility.json
```

These scripts keep the images on your machine: the model runs locally, and
the scripts enforce it. They ignore system proxies and refuse a server on
another computer or a model that Ollama forwards to a cloud service, unless
you pass `--allow-remote`.

## Try it without a scan

To see the tools work before you trust them with your own study, or to work
on the code, run them on a made-up study. No model and no real scan needed;
run from the repository root:

```bash
python skills/read-medical-scan/scripts/make_synthetic_study.py --out work/study
python skills/read-medical-scan/scripts/dicom_inventory.py work/study
python skills/read-medical-scan/scripts/dicom_to_png.py work/study --out work/png
python skills/read-medical-scan/scripts/series_sanity.py work/png/MR_1_SYN_SAG
python skills/read-medical-scan/scripts/make_noise_control.py work/png --out work/noise
python skills/read-medical-scan/scripts/series_sanity.py work/noise/MR_1_SYN_SAG
python skills/read-medical-scan/scripts/make_report.py --images work/png --template work/findings.json
python skills/read-medical-scan/scripts/make_report.py work/findings.json --images work/png --out work/report.html
```

The first line writes a fake study: geometric shapes, no anatomy. The sixth
line is meant to fail - it shows the check rejecting a noise twin. The last
two leave `work/report.html`, an empty example of the page.

## Tell us how it went

The skill gets better when people who ran it on their own study say what
happened: what kind of study, which model, what the checks said, where the
skill let you down, what you would change. Open an issue with the "field
report" form. It needs no programming, and it is the most useful thing you can
add.

Words and numbers only. Never post a real scan, a screenshot of one, the
report page, the text of a medical report, or anything that identifies a
patient - not in an issue, not in a pull request, not in a discussion.

Results on other models, new pitfalls, notes on running the skill with other
assistants and fixes are welcome too. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Stories

Wrote about how you used it - on your blog, on a forum, anywhere? Send the
link; if it fits the conditions listed in [docs/stories.md](docs/stories.md),
it goes there. The story stays on
your page; here there is only the link. Stories where the skill did not help
are as welcome as the others.

## License

MIT. See [LICENSE](LICENSE).
