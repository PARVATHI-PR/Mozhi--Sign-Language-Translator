# Dataset and pipeline audit

Generated from `E:\sign_language\work\kd_mslrt_experiment\_run_data`. This audit reads cached arrays/manifests only; it does not modify source data.

## Split and signer metadata

- Samples: train 485, dev 97, test 98 (total 680).
- The manifests contain no reliable signer/session/source identifiers; signer-disjointness is unknown.
- The historical 98-sample test split has existing reported CTC metrics, so it is not untouched and is excluded from optimization.
- The separate 204-sample phrase-classification split is not this CTC test task.

## Inputs, labels, and CTC checks

- 100 English phrase folder labels, 167 gloss tokens.
- Input cache arrays are 48x276: 258 MediaPipe hand+pose channels plus 18 adapter zeros. No face landmarks are included.
- Non-finite values among real 258 channels: 0.
- Hand-all-zero frames: 7626/32640; pose-all-zero frames: 1/32640; whole-feature-zero frames: 0/32640.
- Base CTC target validity failures at 48 steps: 0; the 24-step pooled KD student would have 0 too-long targets. Maximum target plus repeated-token minimum is 8; adjacent repeated token pairs total 0. Blank ID is 0.
- Gloss strings are candidate sentence-level annotations with no timing; no fluent signer review was found. These are not validated ground truth.

## Duplicate and imbalance audit

- Exact feature-array duplicate groups: 0; groups crossing train/dev/test: 0.
- Exact sampled-video-array duplicate groups: 5; groups crossing splits: 2.
- Existing source audit found five exact duplicate groups and five near-duplicate candidate pairs among the 487 eligible source clips; derivative/source relationships remain unresolved.
- Similar-but-not-identical videos are not ruled out by exact hashes. Perceptual near-duplicate review is still needed.

## Per-phrase counts

| Phrase label | Clips |
|---|---:|
| No need to worry dont worry | 1 |
| i dont agree | 1 |
| what have you planned for your career | 3 |
| do not abuse him | 6 |
| do not be stubborn | 6 |
| he is on the way | 6 |
| how are things | 6 |
| i am (age) | 6 |
| i am very happy | 6 |
| now onwards he will never hurt you | 6 |
| tell me truth | 6 |
| what do you do | 6 |
| what happened | 6 |
| where are you from | 6 |
| you do anything, i do not care | 6 |
| He is going into the room | 7 |
| This place is beautiful | 7 |
| are you free today | 7 |
| are you hiding something | 7 |
| bring water for me | 7 |
| can you repeat that please | 7 |
| comb your hair | 7 |
| congratulations | 7 |
| could you please talk slower | 7 |
| do me a favour | 7 |
| do not hurt me | 7 |
| do not make me angry | 7 |
| do not take it to the heart | 7 |
| do not worry | 7 |
| do you need something | 7 |
| had your food | 7 |
| he came by train | 7 |
| he she is my friend | 7 |
| he would be coming today | 7 |
| help me | 7 |
| hi how are you | 7 |
| how can i help you | 7 |
| how can i trust you | 7 |
| how dare you | 7 |
| how old are you | 7 |
| i am afraid of that | 7 |
| i am crying | 7 |
| i am feeling bored | 7 |
| i am feeling cold | 7 |
| i am fine. thank you sir | 7 |
| i am hungry | 7 |
| i am in dilemma what to do | 7 |
| i am not really sure | 7 |
| i am really grateful | 7 |
| i am sitting in the class | 7 |
| i am so sorry to hear that | 7 |
| i am suffering from fever | 7 |
| i am tired | 7 |
| i can not help you there | 7 |
| i do not agree | 7 |
| i do not like it | 7 |
| i do not mean it | 7 |
| i got hurt | 7 |
| i need water | 7 |
| i promise | 7 |
| i really appreciate it | 7 |
| i somehow got to know about it | 7 |
| i was stopped by some one | 7 |
| it does not make any difference to me | 7 |
| it was nice chatting with you | 7 |
| let him take time | 7 |
| my name is xxxxxxxx | 7 |
| nice to meet you | 7 |
| pour some more water into the glass | 7 |
| prepare the bed | 7 |
| shall we go outside | 7 |
| take care of yourself | 7 |
| thank you so much | 7 |
| that is so kind of you | 7 |
| try to understand | 7 |
| turn on light turn off light | 7 |
| we are all with you | 7 |
| wear the shirt | 7 |
| what are you doing | 7 |
| what did you tell him | 7 |
| what do you think | 7 |
| what do you want to become | 7 |
| what is your phone number | 7 |
| what you want | 7 |
| when will the train leave | 7 |
| who are you | 7 |
| why are you angry | 7 |
| why are you crying | 7 |
| why are you disappointed | 7 |
| you are good | 7 |
| you are welcome | 7 |
| you can do it | 7 |
| you need a medicine, take this one | 7 |
| can i help you | 8 |
| go and sleep | 8 |
| i enjoyed a lot | 8 |
| i like you i love you | 8 |
| speak softly | 8 |
| you are bad | 8 |
| serve the food | 9 |

## Assessment

The cache can support exploratory train/dev optimization of a phrase-to-gloss CTC pipeline, but not a defensible unseen-signer estimate. We retain the supplied test set without evaluating it because it has already been used in historical reporting. Split leakage through signer overlap or unresolved derivatives cannot be excluded. Data audit should be treated as provisional until the source videos, annotations, signers, and duplicate lineage are reviewed.
