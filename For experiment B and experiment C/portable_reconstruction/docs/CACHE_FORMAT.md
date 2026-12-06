# Experiment C portable cache

A folder contains `manifest.json` and numbered `.npz` files. Files contain only numeric arrays, loaded with `allow_pickle=False`. Inputs are read-only during evaluation. The manifest stores SHA-256 checksums for every frame; all are verified before the benchmark begins.

Example manifest:

```json
{
  "format_version": 1,
  "metadata": {"source": "my recording", "video_fps": 20},
  "frames": [
    {"file": "frame_000000.npz", "sha256": "actual checksum"},
    {"file": "frame_000001.npz", "sha256": "actual checksum"}
  ]
}
```

Every frame supplies:

- `K`: float64 3 × 3 pinhole intrinsics for the processing resolution.
- `timestamp`: scalar seconds, strictly increasing.
- `depth`: optional only in explicit monocular mode; H × W optical-axis z, meters, registered to current pixels. Nonpositive/nonfinite pixels are invalid depth.
- `gt_c2w`: optional 4 × 4 OpenCV camera-to-world transform. If any frame lacks truth, trajectory errors are omitted for the entire run. It is never provided to the estimator after initialization.

Frame zero additionally supplies `initial_c2w`, a valid 4 × 4 initial camera-to-world pose. Use a known initial pose or explicitly document that frame-zero truth was used. All later frames supply:

- `first`: N × 2 float64 pixel coordinates in the immediately preceding processed frame.
- `second`: N × 2 float64 corresponding coordinates in this frame.

N may be less than eight, including zero: these frame pairs must be represented, rejected by the estimator, counted in reliability, and retained as held-pose frames. Do not drop them while exporting. Pixel and depth coordinates must refer to the same resized image; if resizing, scale K and coordinates consistently. Changing frame subsampling changes RPE's interval and must be documented.

The design row is `[u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]`, i.e. row-major F coefficients. Camera coordinates use +X right, +Y down, +Z forward. For recorded world-to-camera extrinsics R,t, set `c2w[:3,:3]=R.T` and `c2w[:3,3]=-R.T@t`. Do not supply MuJoCo world transforms without the appropriate conversion.

Use `save_frame` and `finish_cache` from `ise633_eval.cache` to create a cache from another reader. The `demo` command is an executable reference. It produces a synthetic nonplanar scene, not a physical simulator recording.
