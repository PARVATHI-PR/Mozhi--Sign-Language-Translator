# Feature layout specification — observed implementation

Feature version: mediapipe_258_audit_v1 (audit capture; does not change app checkpoint contract).

| Flat index range | Component | Fields / order |
|---|---|---|
| 0–62 | First detected hand slot | 21 landmarks in MediaPipe order; each x, y, z |
| 63–125 | Second detected hand slot | 21 landmarks in MediaPipe order; each x, y, z |
| 126–257 | Pose | 33 pose landmarks in MediaPipe order; each x, y, z, visibility |

- Hand block width: 21×3=63. Slot identity is detector return order, not verified left/right identity. MediaPipe handedness exists in the result but frame_features ignores it.
- Pose block: 33×4=132. Visibility is included as returned. No low-visibility masking or coordinate normalization is applied here.
- Total: 126 + 132 = 258 float32 values per frame.
- x/y are normalized image coordinates; z follows MediaPipe image-relative depth convention. Pose visibility is a confidence-like value.
- Missing hand blocks and missing pose block remain zero.
- Pixel input: resize to 640×360 and convert BGR to RGB before MediaPipe.
- Feature version intentionally records the observed legacy order. It is not guaranteed signer-side invariant and must not be relabeled left/right.

The mapping above is verified from code structure and the executed output shape. It is not a linguistically validated representation.
