# Video validation report

Executed full-frame decode and SHA-256 audit for every source path in the selected Phase 2 manifest. OpenCV Windows environment, project Python 3.12.10, OpenCV 5.0.0.

Result: 487/487 videos opened and decoded to end; zero empty frames observed; zero decode failures. Indexed files report 25 FPS and 1920×1080. Frame counts and durations are in video_validation.csv and master_manifest.csv. No source file was repaired, replaced, or excluded.

This confirms container decoding, not correct sentence meaning or signer visibility. Phase 2's unindexed 195 videos remain out of scope.
