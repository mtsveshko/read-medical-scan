# Pre-registration template

Fill this in **before** measuring anything on the images, and before looking at
the region in question. The point is simple: a rule declared after the result
is a description of the result.

Keep the file. If a declared control fails, do not quietly switch methods:
write an addendum that says what failed, what changes, and what stays fixed.

---

## 0. What cannot be done and is not attempted

State which comparisons this study does not allow, and what every comparison
below will be instead: structure against structure in the same slice, slice
against slice in the same stack, tissue against known tissue in the same frame.

## 1. Geometry read first

Series, slice count, slice spacing and thickness, stored pixel size and the
**acquired** element size. Reading these is not a measurement of the question.

## 2. The rule for what counts as the tissue

- How the signal band is calibrated, on which known tissues, in which frame.
- That labelling runs on the full slice, with no crop beforehand.
- How area or volume is computed: pixel count times pixel area; volume from
  slice **spacing**. Report the number of independent acquired elements next to
  it, so nobody takes interpolation for resolution.

## 3. Noise floor - measured, not assumed

The spread of every reported quantity when:
- the threshold moves by one robust standard deviation;
- the boundary is eroded or dilated by one acquired element;
- the reference region is placed slightly differently.

A number without this spread is not reported.

## 4. The declared threshold

The quantity, the direction, and the bar it has to clear - both a relative size
and a multiple of the noise floor. State why this bar and not another. Below
either bar the result is "not significant by the pre-declared rule".

## 5. Slice selection - fixed in advance

Which slices are used and the rule that selects them. No slice may be dropped
after its number is seen.

## 6. The right to say "there is none"

Before declaring absence: implant a synthetic object of the right size and
shape **into the tissue in question** (not into a different background), at
several sizes and contrasts, and report the smallest one the method recovers.
Only sizes at or above that floor may be called absent - and even then this is
a statement about the method on this image, not a detection rate.

## 7. Controls

For each measurement, the same measurement on tissue whose answer is known, in
the same frame. If the control comes out the same as the target, the method is
measuring something else.

## 8. A weakness of the main test, stated before its result

If a positive result would be strong and a null result weak, or the reverse,
write that down now, so it cannot be claimed as a strength afterwards.

## 9. Not allowed

- No diagnosis.
- No number without a control measured the same way in the same frame.
- No threshold changed after the result is seen.

---

## Addendum (only if a declared control failed)

Date. What failed and how it was detected. What changes (method only). What
does not change (the threshold in section 4).
