# Literature notes

Guideline §4 asks for an *analytical* review: objective, method, data,
findings, limitations, relevance. Fields marked **[verify]** are from memory /
abstracts and must be checked against the full paper before they go into the
report (guideline §12: no fabricated details).

## Core references (chosen in the proposal)

### [1] Talker & Moses, "Viewpoint-Independent Book Spine Segmentation", WACV 2014, doi:10.1109/WACV.2014.6836066
- Objective: segment spines in shelf photos taken from arbitrary viewpoints.
- Method: line-based segmentation that accounts for perspective **[verify details]**.
- Relevance: motivates our homography-based rectification (`rectification.py`)
  and the v2 per-boundary line fitting; our v1 assumes a near-frontal view.

### [2] Yu, Zhang & Cheng, "Book Spine Segmentation for Various Book Orientations", GCCE 2015, doi:10.1109/GCCE.2015.7398501
- Objective: handle spines that are not upright (leaning / lying books).
- Relevance: our v1 handles only one dominant (global) orientation per photo;
  this paper is the reference for the "various orientations" limitation.

### [3] Tsai et al., "Combining Image and Text Features: A Hybrid Approach to Mobile Book Spine Recognition", ACM MM 2011, doi:10.1145/2072298.2071930
- Objective: recognise spines from a phone photo against a book database.
- Method: spine segmentation from long line segments, then a hybrid of
  local image features and OCR text **[verify details]**.
- Relevance: same problem; we use only the text cue (no visual-feature DB),
  so our system works for books that are not in any database.

## Newer work (suggested additions, verified to exist)

### Ma et al., "An Accurate Book Spine Detection Network Based on Improved Oriented R-CNN", Sensors 24(24):7996, 2024, doi:10.3390/s24247996
- Deep oriented-box detector for spines; reports 90.22 % mAP on their spine dataset.
- Use in report: the learning-based alternative to our classical pipeline
  (needs labelled training data and a GPU; ours needs neither but is less robust).

### Llabrés et al., "Image-text matching for large-scale book collections", arXiv:2407.19812, 2024
- SAM segmentation + commercial OCR, then matching noisy OCR text to a list
  of 15k (closed set) / 2.3M (open set) titles; publishes an annotated
  bookshelf dataset from a public library in Spain.
- Use in report: closest modern counterpart of our OCR + fuzzy matching stage;
  possible public benchmark (check licence).

### Yang et al., "Smart Library: Identifying Books in a Library using Richly Supervised Deep Scene Text Reading", arXiv:1611.07385, 2016
- Deep scene-text reading for library inventory; notes that hand-crafted
  spine segmentation suffers from distortion and low contrast between books
  — exactly the failure modes we measure.

## Tools / external components (guideline §7)
| Component | Version | Licence | Use |
|---|---|---|---|
| Tesseract OCR | 5.x | Apache-2.0 | text recognition (black box) |
| pytesseract | 0.3.x | Apache-2.0 | Python wrapper |
| OpenCV | 4.x / 5.x | Apache-2.0 | reference implementation, I/O, drawing |
| NumPy | 2.x | BSD | our own implementations |
No third-party repository code was copied into this project.
