# Optional MemryX MX3 face-region evidence

This sample is an external **face detector**, not a replacement for Interview Scope's MediaPipe face-landmarker stage. It proposes source-pixel boxes and five points. No speaker identity, facial action scores, dense mesh, head transform, or deception score is emitted. Selection requires an independently verified on-screen anchor and goes empty for an ambiguous or missing match. A high detector confidence is not identity.

## Setup / hardware

Tested on Windows with a four-chip MX3 device through the already running vendor shared-mode manager on localhost. The C++ sample uses the installed SDK, not the Python shim and not a CPU neural-detector fallback. No device config/service changes, model redistribution, or automatic downloads. Python uses OpenCV for frame decode/padding/NMS and ONNX Runtime for the matching companion graph's shape transformations and sigmoid. The detector forward pass runs on MX3.

From a Visual Studio x64 developer terminal, with the installed SDK path:

```powershell
$Sdk = 'C:\Program Files\MemryX'
cl /nologo /std:c++17 /EHsc /MD /I"$Sdk\include" scope_mx3_yunet.cpp /link /LIBPATH:"$Sdk\lib" memx-accl.lib udriver.lib ws2_32.lib /OUT:scope_mx3_yunet.exe
$env:Path = "$Sdk\lib;$env:Path"
```

Use a matching YuNet DFP and companion ONNX, acquired independently under their applicable model licenses; this sample ships neither. The tested asset was a YuNet 640×640 DFP with ports 258…280 in even increments, corresponding to strides 8/16/32 classification, boxes, objectness, and five-point keypoints. An exact named YuYu-FaceNet artifact has not been verified. Do not rename or present YuNet or a standalone 68-point landmark DFP as that artifact.

## A bounded working-copy request

```json
[{"frame": 100, "roi_xywh": [0, 0, 400, 280], "anchor_xy": [110, 140]}]
```

`frame` is the zero-based decoded frame index of the CFR working copy used by Interview Scope, not output playback time. ROI and anchor are optional, in original working-copy pixels. Failing or omitted selection does not pick the highest-scoring subject. A request can carry 1–48 frames. The tool fails before emitting evidence on wrong hardware, port mismatch, decode errors, or timeout.

```powershell
python scope_mx3_yunet.py --video working.mp4 --requests frames.json --runner scope_mx3_yunet.exe --dfp yunet.dfp --post yunet_post.onnx --output detections.json
```

## Integration boundary and verification

An optional Interview Scope consumer could read this evidence as explicit ROI proposals for a compatible mesh backend, mapped by the same source hash and frame number. Require matching input and preserve gaps. Do not insert this detector output into `faces_raw.npz`: stage s07_face expects 478 ordered landmarks, 52 blendshapes, and 4×4 transforms. An independently available 68-point DFP was verified on hardware, but is not schema-compatible either. The contributor-facing path is source only, with no recorded frames, generated binaries, or personal video.

Local acceptance on two real frames: the verified witness-shot anchor selected the sole face in a witness shot; the senator-shot anchor selected the intended face even though a bystander had a slightly higher confidence. This demonstrates hardware execution and explicit selection on those two frames, not measured sequence accuracy. A full adapter would still need a compatible dense landmark/expression/pose route, frame-level tests across camera cuts, and measured comparison with the existing backend.
