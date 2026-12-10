# Error Review Annotation Guide (#57, #78)

Two annotators independently classify each sampled model error into exactly
one category. The goal is to explain *why* the error happened — model fault,
image ambiguity, mixed materials, or a questionable dataset label — not to
relabel the datasets or to re-judge the model.

## The four categories

| Category | Use when |
|---|---|
| `visual_ambiguity` | From the image alone, both the true label and the predicted label are plausible, or the visible evidence cannot distinguish between them. |
| `mixed_materials` | The item (or scene) visibly contains more than one material, and the prediction matches a secondary/visible component rather than the labelled (primary) material. |
| `possible_label_issue` | The visible evidence clearly contradicts the true (dataset) label — the predicted label looks like the correct description of what is shown. |
| `clear_prediction_error` | The true label is clearly supported by visible evidence and the prediction is clearly contradicted. The model's mistake, with no ambiguity excuse. |

## Decision order (use top-down; first match wins)

1. **Label contradicted?** Look at the image, then at the true label. If the
   object is *clearly* a different material/object than the true label (e.g.
   a clean, intact, recognisable plastic bottle labelled `trash`, predicted
   `plastic`) → `possible_label_issue`.
2. **Multiple materials visible?** If the item is composite or clearly made
   of several materials (plastic-coated paper cup, glass jar with a metal
   lid, multi-material pouch) and the prediction names one of the other
   visible materials → `mixed_materials`.
3. **Both labels plausible from visible evidence?** → `visual_ambiguity`.
   This includes *sharp, good-quality* images: ambiguity is about evidence,
   not blur. Examples: transparent glass vs plastic (material not readable
   from the surface), crumpled paper vs cardboard (thickness not readable),
   an object that is small, cropped, occluded, or in clutter, or — key case
   below — a residual-category item that visually resembles a material class.
4. **Otherwise** the true label is visibly supported and the prediction is
   not → `clear_prediction_error`.

Priority rationale: a contradicted label (#1) overrides everything; visible
multi-material content (#2) is a concrete observable fact and overrides a
general "hard to tell" (#3). `clear_prediction_error` is the residual
category — use it only when the above three genuinely do not apply.

## Worked example: plastic-looking item labelled `trash`

`trash` (TrashNet) and `Miscellaneous Trash` (RealWaste) are **residual
categories, not materials**: they collect items that are dirty, damaged,
unidentifiable, composite, or otherwise not a standard recyclable object of
a named material class (cardboard/glass/metal/paper/plastic). So a
plastic-*looking* item can legitimately be `trash`. Decide by visible form:

- **Crushed/dirty plastic fragment, bag, film, or unrecognisable plastic-like
  debris, no bottle/container shape** → `visual_ambiguity`. The material
  guess (plastic) is reasonable from the pixels, but the item is not a
  recognisable recyclable plastic object, so `trash` is also defensible.
  Not `clear_prediction_error` (the model read the material plausibly) and
  not `possible_label_issue` (nothing clearly contradicts `trash`).
- **Clean, intact, immediately recognisable plastic bottle/container**
  → `possible_label_issue`. Nothing visible explains `trash`; the model's
  answer describes what is shown.
- **Plastic-coated/composite item** (e.g. coated paper cup, multi-layer
  pouch) labelled `trash`, predicted `plastic` → `mixed_materials`.
- **Clear plastic bottle labelled `plastic`, predicted `trash` (or `glass`)**
  → `clear_prediction_error`, provided bottle cues (form, cap, PET
  transparency) are clearly visible.

## "I can't tell, but the image isn't blurry"

That is exactly `visual_ambiguity`. Sharpness is irrelevant; ask instead:
*"Can I point to a visible feature that proves the true label over the
predicted one?"* If you cannot — because the two classes overlap visually
(paper/cardboard, glass/plastic, trash/plastic, trash/metal), the
distinguishing feature is hidden/cropped/occluded, or the item belongs to a
residual category — choose `visual_ambiguity` and optionally note why
(`transparent`, `cropped`, `both plausible`, `residual trash overlap`).
"I genuinely cannot tell" is a valid, informative annotation, not a failure
to label. Do not force a guess into `clear_prediction_error`.

## Rules for both annotators

- Judge **only from the image**. The displayed true/pred labels and the
  model's confidence are context, not evidence — models are confidently
  wrong on exactly these sampled errors. Do not use confidence to decide.
- Annotate **independently**: no discussion, no shared screen, no internet
  or reverse-image search. Agreement is measured with Cohen's κ; independence
  is what makes it meaningful.
- Pick **exactly one** category per item using the decision order above.
  If torn between two, apply the order; add a short note if helpful.
- Do not leave items blank. A note is optional and never changes the category.
- Dataset notes: TrashNet is mostly a single item on a plain background;
  RealWaste is cluttered real-world scenes (note clutter/occlusion);
  MMoRWaD `composite` is by definition a multi-material item, so
  component-material predictions there are usually `mixed_materials`.

## Sample selection rule (60 items)

From the primary model's out-of-fold errors (`eva02_base_448`, primary
group-CV folds, all three datasets), per dataset (20 each): the 10
highest-confidence errors, plus 10 more taken round-robin from the 5 most
frequent true→pred confusion pairs (highest-confidence error first within
each pair), deduplicated and back-filled by confidence. Generated by
`scripts/eval/select_error_review_sample.py`; selection source is recorded
per row in `results/summary/error_review_sample60.csv`.
