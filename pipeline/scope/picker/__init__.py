"""Learned moment picker (Phase 9, optional).

A dilated TCN over per-clip features predicts where a reviewer would put a close-up. It only re-ranks s11's
measured candidates (`candidates.detector: learned`); every number on screen still comes from measurement.
features.py (inputs), model.py (network), train.py (`scope train`), infer.py (ONNX Runtime inside s11).
"""
