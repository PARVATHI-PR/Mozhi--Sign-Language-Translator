# Consented recording fallback plan

Use this if CSLTR annotation/index gaps prevent a signer-disjoint phrase evaluation or if Mozhi's target expands beyond its phrase set. This is a proposal; do not record until each participant has given informed consent.

## Pilot scope

- Start with 10–20 commonly needed phrases chosen with fluent ISL signers. The panel selects phrases and validates the intended gloss/meaning; this document does not prescribe hand movements or claim any gloss is correct.
- Recruit at least 5 consenting signers, ideally with varied age/gender/region and signing experience. Five is still a small student-project sample and cannot represent all ISL variation.
- Record at least 5 repetitions per signer per phrase, in randomized order with rest breaks. This yields about 250–500 clips, enough for a small phrase-class pipeline pilot.
- For an honest signer-held-out test, use 3 signers for train, 1 for development, and 1 held-out signer for test; keep every clip and session from a person entirely within one split. If the held-out signer is too small for reliable metrics, add a second held-out person rather than splitting that person's clips across sets.

## Recording protocol

- Fixed camera at eye/torso height, landscape 1080p or better, 25–30 fps; full face, shoulders, arms, and hands remain inside frame.
- Record a plain contrasting background with even front lighting; repeat a smaller condition set with normal room lighting/background to measure robustness.
- Save original MP4 unchanged; assign random clip IDs that do not reveal participant names. Keep identity-to-ID key encrypted and separate from project data.
- Capture separate clip boundaries with a short neutral interval before/after each performance; keep phrase prompt metadata separate from videos so the model cannot read prompt text in frame.
- Note camera, resolution, FPS, lighting, distance, signer code, session code, prompt, and any incomplete/occluded attempt. Retake only with participant agreement and keep a record of exclusions.

## Annotation and consent

- A fluent ISL signer validates each intended sign/gloss sequence and intended English meaning. A second reviewer adjudicates disagreements; preserve alternate accepted interpretations rather than forcing a single reference.
- Store phrase label, proposed gloss sequence, reviewer IDs/role, date, confidence/disagreement, and boundary timestamps only if actually annotated.
- Consent form should explain recording, face/body video, storage location, who may view it, model training, classroom/demo display, any cloud transfer, retention/deletion, whether raw data may be shared, and withdrawal deadline/process. Obtain separate opt-in for public release and for model use; declining public release must not prevent participation.
- Minimize access, encrypt storage, keep a deletion schedule, and do not publish identifiable videos without explicit release rights.
- Do not recruit minors for this pilot unless institutional policies and guardian consent/ethics review are in place.

## Limits

This fallback supports only the selected phrase vocabulary and documented recording conditions. It does not by itself establish broad signer generalization, continuous segmentation, or open English translation. Obtain institutional ethics guidance before collection if required by the school/project.
