# Optional MemryX ROI quality check

`scope mx3-qa` compares independently anchored face-region evidence from a MemryX
hardware-only detector against Scope's existing native per-frame dense-landmark
boxes. It does not install a runtime, run the accelerator, change the pipeline,
identify faces, or change any measurements or conclusions. Similar boxes mean
the two backends saw the same region, not independent proof of identity.

First analyze a clip normally to produce a cache with `working.mp4`, `ingest.json`,
and `faces_raw.npz`. Feed **that exact working copy** to the external MX3 ROI
producer. Then run:

```sh
scope mx3-qa cache/<clip-id> detections.json --output mx3-comparison.json
```

The external producer supplies JSON version `1`, backend
`MemryX MX3 via vendor shared manager`, `cpu_neural_detector_fallback: false`,
`scope_mesh_compatible: false`, and `coordinate_space: "working-copy source pixels, x/y/width/height"`.
Include SHA-256 strings under `video_sha256`, `dfp_sha256`, and `post_sha256`.
The `frames` array holds 1–48 unique zero-based working-copy frames, each with
`frame`, `detections` (each containing `box_xywh`), `selected_index` (zero-based
or null), and `selection`. Optional `roi_xywh` bounds the candidates, and
optional `anchor_xy` records an externally confirmed on-screen point.

With no anchor, use `selection: "unrequested"` and a null selection. With an
anchor, the selection is `"selected"` only when exactly one detection contains
it; use `"miss"` for none and `"ambiguous"` for several, both with null selection.
A detector score cannot select a face or override an anchor. Verify the subject
before selecting the anchor.

The command checks video hash, container geometry, cached native geometry and
frame bounds before comparing. It reports IoU only for a uniquely overlapping
native box. Missing and ambiguous detections remain gaps. It writes a new QA
report without replacing any existing file. The report captures input hashes;
those hashes identify the inputs, not remotely attest hardware execution.
No MX3 inputs are passed to the dense landmarker: Scope still measures its
own 478-point mesh, blendshapes, and transforms separately.
