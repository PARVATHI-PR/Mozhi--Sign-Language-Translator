# Temporal processing audit

Selected task remains closed-set whole-phrase classification. Legacy offline code samples approximately 12 FPS using stride=max(1, round(fps/12)); for 25 FPS that is every second frame (effective 12.5 FPS). It then linearly interpolates all sampled frames to exactly 48 equally spaced feature frames, regardless of clip duration. No explicit frame indices are returned or persisted by the legacy function.

The three sample videos had 49, 53, and 65 sampled feature frames before resampling; each output was 48×258. Resampling can interpolate coordinates between observed frames; this is not frame duplication by explicit selection, but it can smooth/erase short events. Clip duration spans 2.04–7.68 seconds across the manifest, so fixed 48-frame interpolation compresses longer events and stretches shorter ones.

Live mode samples on wall clock at 12 FPS and uses the last 48 frames (nominally about 4 seconds), rather than resampling the complete action. That temporal segmentation differs from training. The same frame-level extractor is shared, but whole-sequence inputs are not equivalent. No Phase 3 test exists, so suitability cannot be accepted quantitatively. Preserve legacy code for checkpoint compatibility; report the mismatch as a blocking pipeline risk.
