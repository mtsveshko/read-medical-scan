# Contributing

This project grows by people running the skill on their own studies and saying
what happened.

## The one hard rule

**No real patient data. Ever.** No DICOM files, no images made from a real
scan, no screenshots of a viewer, no report text, no names, dates, clinics or
record numbers - not in issues, pull requests, discussions, commit messages or
test fixtures. This includes your own scans, and it includes the page that
`make_report.py` builds: that file holds your images.

You run the skill on your own study, on your own machine. What comes back here
is what the tools and the model did, in words and numbers. The tests in this
repository run on the synthetic study that `make_synthetic_study.py`
generates; if you need a new kind of input to show a problem, extend the
generator.

Describe what a model did in words and numbers. A short quote of a model's
answer **to a noise control** is fine, with one care: leave out counts and
sizes, because a noise set has as many frames as the series it was built from.

Automated checks reject image and DICOM files. They cannot catch a sentence
that retells someone's findings, so reviewers will.

## What we are looking for

**How it went on your own scan.** Open an issue with the "field report" form:
what kind of study, which model, what the checks said, where the skill let you
down, what you would change. This needs no programming and is the most useful
thing you can add.

**A result on another model or another kind of scan.** Run the noise control
or the suggestibility test and add one line to the table in
[docs/results/README.md](docs/results/README.md).

**A new pitfall.** Something that went wrong while reading a study with an AI
model, and what guards against it. Open an issue with the "pitfall" template,
or add a row to [docs/pitfalls.md](docs/pitfalls.md). Say what happened, not
what you think of the model in general: "on noise it described normal anatomy
under this prompt", not "model X is unreliable".

**A link to your own write-up.** If you wrote about how you used the skill -
on your blog, on a forum, anywhere - send the link and it goes into
[docs/stories.md](docs/stories.md). The story and its details stay on your
page; the conditions for a link are listed there.

**Notes on running the skill with another assistant**: where the folder goes,
what had to be said differently, what did not work.

**Fixes and tests** for the scripts.

## Working on the code

```bash
pip install -r requirements-dev.txt
pytest
```

- Write the test first and watch it fail. A fix without a test that failed
  before it is a guess.
- Tests run on the synthetic study and on a stand-in model server
  (`tests/fake_ollama.py`): no GPU, no model download, no network.
- Scripts print clear errors and exit non-zero; a traceback is a bug.
- A script must never silently skip data. If something could not be read,
  count it and say so.
- Plain ASCII text only.

## Reviews

The project is maintained in spare time, with the help of an AI assistant.
Replies can take a while.
