# Pitfalls

Each entry names a failure mode, what it looks like, and what guards against
it. The entries come from running these tools and several vision models; add
yours (see [CONTRIBUTING](../CONTRIBUTING.md)).

Script names refer to `skills/read-medical-scan/scripts/`.

## Getting from files to pixels

| Pitfall | What it looks like | What guards against it |
|---|---|---|
| The image is a black rectangle | Raw 12-16 bit pixel data written straight to an image file is unreadable. | `dicom_to_png.py` applies the window stored in the file, a CT preset, or a percentile stretch. |
| Slices vanish without an error | Many exports are compressed (JPEG-LS, JPEG 2000). Without the decoder installed, every slice fails to load and a naive reader simply skips it. | `dicom_to_png.py` counts undecodable slices, names the missing decoder and exits non-zero. |
| Slices come out shuffled | Sorting by the Z coordinate works only for axial stacks; a sagittal series has a constant Z. | `dicomlib.py` sorts by position along the plane normal. |
| Every count is doubled | Exports often carry the same study twice. | Deduplication on `SOPInstanceUID`; `dicom_inventory.py` reports how many duplicates it dropped. |
| A damaged file hides among the clutter | A clinic disc always carries files that are not images, so a count of "skipped files" is never zero and a broken DICOM file disappears in it. | `dicom_inventory.py` and `dicom_to_png.py` name unreadable DICOM files separately and exit non-zero. |
| A stack with a hole reads like a whole stack | With slices missing from the middle, every per-series number still looks normal. | Slice spacing is checked across the whole series; `IRREGULAR SPACING` in the inventory, `spacing` in `series.json`, a failed check in `series_sanity.py --dicom`. |
| Two runs mixed in one folder | Converting a second time into the same output folder leaves slices of the earlier run beside the new ones, and later steps read the whole folder. | `dicom_to_png.py` replaces the slice images it wrote before; several studies in one input get separate folders. |
| The series label lies about the plane | A label is typed by a protocol. The geometry is written by the scanner. | `dicom_inventory.py` derives the plane from `ImageOrientationPatient`. |
| Patient identity leaks into prompts | Header dumps get pasted into chats, model prompts and bug reports as they are. | `dicom_inventory.py` hides name, ID, sex, age, institution, exam date and DICOM UIDs unless asked. |

## Getting a model to look

| Pitfall | What it looks like | What guards against it |
|---|---|---|
| Anatomy described where there is none | Given frames of white noise and a closed clinical question, a medical vision model reported the structure intact on every slice, with high confidence, and called the image quality adequate. | Noise control: `ask_local_model.py --noise-control`, `make_noise_control.py`. |
| A closed question triggers a template | The same model on the same noise, asked openly what it saw, answered that the images were heavily corrupted and no structure could be discerned. The wording of the question mattered more than the model. | Skill step 4: open description first, narrow questions after. |
| A confident wrong plane | Asked which plane a coronal slice is in, a model answers "sagittal" with high confidence: that is the common view in its training data. | Pass header facts with `--context` instead of making the model guess them. |
| An organ that is not in the image | On a synthetic phantom - an ellipsoid with two rods and a small sphere - a model reported a CT of the brain with a lesion in it. It did not say "this is not a medical image"; it invented anatomy. | Compare the answer with `series.json`; on a mismatch discard the whole answer. |
| Agreement that means nothing | A model that confirms whatever finding the prompt suggests is following the prompt. | `suggestibility_test.py`: a neutral prompt, a true lead and a false lead. |
| The first images silently drop out | Each image costs hundreds of tokens. A long stack overflows the default context window and the earliest images are discarded without any error. | `ask_local_model.py` sizes the window from the image count and warns when it is full. |
| "Local" that is not local | A request to a model on the same machine can still leave it: through a system proxy, through a server address that points elsewhere, or through a model the local server forwards to a cloud service. | `ask_local_model.py` ignores proxies and refuses a remote server or a cloud model without `--allow-remote`. |
| A few noise frames in a real stack | Averaged over the stack, a few frames of noise among real ones still pass a whole-stack check. | `series_sanity.py` judges every frame and names the ones that are noise or blank. |
| Names burned into the picture | Ultrasound clips, screen captures and dose reports carry patient details as pixels, where no header setting can hide them. | `dicom_to_png.py` prints a note for such series and marks them in `series.json`. |
| The capability list is wrong | A model listing can report no vision for models that have it, while the per-model query reports it correctly. | `ask_local_model.py` checks the per-model capabilities before sending anything. |
| "The image never arrived" - or did it? | A delivery test that asks a model to read small digits off a card gets wrong but digit-shaped answers: the image arrived and was read badly. Asking it to count large coloured discs settles the question. | Test delivery with something that needs no fine reading. |
| A reader that never looked | In a tool-driven run a model can reach conclusions about a study without requesting a single image. | Log every tool call; tooling planned for 0.2. |
| A reader that finds what it was told to find | A reader given the report, or the person's worry, before looking describes the report. | Skill step 4: a blind description, written to a file before the report is opened; a reader who already knows marks its reading `informed`. |

## Numbers

| Pitfall | What it looks like | What guards against it |
|---|---|---|
| Numbers the model never measured | A model's text is full of numbers nobody can trace. A probe that returns signal values only together with control tissues from the same frame, and an audit that traces every number in the final text to a tool call, make them traceable. | Skill step 8; tooling planned for 0.2. |
| Honest numbers, wrong place | The numbers can be real and the location wrong: a model measures a "structure" that sits on other tissue. It shows on a second sequence, where the signal behaves in a way the named tissue does not. | Skill step 8: confirm the tissue on a second sequence. Tooling planned for 0.2. |
| A metric with the wrong name | A share of an object's pixels under a threshold gets reported as a detection rate. It can read 100% for an object that changes nothing in the image. | Skill step 8: a threshold share is not detection sensitivity. |
| The threshold decides the answer | A threshold can be the middle of a free parameter that moves by an order of magnitude between equally defensible choices. | [Pre-registration template](prereg-template.md): declare it before measuring. |
| One connected blob, several structures | Connected-component labelling with diagonal contact merges touching structures. A component count is not an object count. | Skill step 8. |
| A control with the same defect | A control measured by a method with the same flaw reads the same as the target and proves nothing. | A control in the same frame, measured the same way, on tissue whose answer is known. |
| "It is not there" without the right to say it | A test object implanted into a different background shows detectability in that background only. | Implant the right size and shape into the right background first. |
| Volumes from slice thickness | Thickness is smaller than slice spacing when there are gaps, and the volume comes out systematically low. | Use the spacing: `step_mm` in `dicom_inventory.py`. |
| Resolution that is not there | The stored pixel can be smaller than the acquired element: the image is interpolated, and error budgets computed from the stored pixel are too optimistic. | Skill steps 2 and 8. |
| A "misregistration" that is physics | A constant offset between two series can be chemical shift rather than misregistration. Shifting the whole image to "fix" it makes things worse. | Know which tissue moved before correcting anything. |
| Cropping before labelling | Objects cut by a bounding box give volumes that are only lower bounds. | Label on the full slice, crop afterwards. |
| A segmentation model outside its training data | A segmentation model can pass a positive control on its own reference data and still fail on a study acquired differently. | Run a positive control, then check the masks by eye. A wrong mask is visible; a wrong sentence is not. |

## Reasoning

| Pitfall | What it looks like | What guards against it |
|---|---|---|
| Voices merge into one | A paraphrase of a report gets taken for the report, and reasoning gets built on the paraphrase. | Source markers on every statement; verbatim quotes. |
| Absence of a sign read as exclusion | Not finding the expected signs of something is not the same as excluding it. A sign can be absent when the thing is present. | The "never" list: never claim you excluded something. |
| Uncertainty read as a negative | "I could not show it" slides into "it is not there". | The "never" list. |
| A picture that illustrates without testing | A carefully made figure can show a claim and be unable to show anything else. | Ask what the picture would look like if the claim were false. |
| A reading that feeds on itself | Earlier sentences - the reader's own or a model's - get cited as evidence in the next round. Each round sounds more certain and rests on less. | Skill step 6: every earlier statement is a claim to test; found again on named frames or withdrawn. |
| A handsome page believed too easily | A figure beside every claim makes a reading look settled. Layout adds persuasion, not evidence. | `make_report.py` puts the checks first, stamps claims of a reader with no passed noise control, and refuses a reading without its limit. |
| The delegated agent that knew nothing | A subagent does not use rules and tools that its task never lists. | Skill section "When you delegate". |
| A reading used against the doctor | A confident model read is easily taken as a reason to skip a doctor. It is not one. | The "never" list. |
