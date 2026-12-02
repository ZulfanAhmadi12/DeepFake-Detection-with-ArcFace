# How the detector works: boxes ① to ⑦

**For:** anyone who wants to understand the method well enough to explain it and answer questions. No machine-learning background is needed.
**Goal:** follow one video from the file on disk to a probability, and know how far to trust that probability.
**Use with:** the [presenter's guide](presentation-notebook-guide.md) (what to say in the notebook) and the [feature spec](../engineering/feature-spec.md) (the exact rules).

Each box has the same parts: the idea, how it works, our code, what happened on our data, differences from the paper where there are any, and questions with answers. "The paper" is Norman & Farid, *Detecting Deepfake Talking Heads from Facial Biometric Anomalies*, WACV 2026. Examples and pictures marked *made up* only illustrate an idea; the others use the saved results. No picture shows a real face.

**Contents:** [The map](#the-map) · [① Frames](#box--video-to-frames) · [② Faces](#box--frame-to-face) · [③ ArcFace](#box--face-to-512-numbers-arcface) · [④ Similarity](#box--pairwise-similarity) · [⑤ Nine statistics](#box--nine-statistics) · [⑥ XGBoost](#box--xgboost) · [⑦ Fair testing](#box--fair-testing) · [From result to app](#from-result-to-app) · [Versus the paper](#our-result-and-the-papers) · [Numbers](#numbers-to-remember) · [Glossary](#glossary)

---

## The map

```mermaid
flowchart TD
    V([Video file]) --> B1["① Frames<br/>video.py"]
    B1 --> B2["② One usable face per frame<br/>faces.py, filters.py"]
    B2 --> B3["③ ArcFace: 512 numbers per face<br/>faces.py"]
    B3 --> B4["④ A similarity score for every pair<br/>features.py"]
    B4 --> B5["⑤ 9 statistics: the shape<br/>features.py"]
    B5 --> B6["⑥ XGBoost<br/>training.py"]
    B6 --> P([Probability of deepfake])
    B7["⑦ Fair testing: how far can we trust it?<br/>grouping.py, training.py, studies.py"] -.-> B6
```

**The idea in two sentences.** In a real video, the face belongs to one person in every frame. A face swap rebuilds the face, so how steady the identity is over the video can be *unusual*, and we measure that.

"Unusual" goes both ways. The paper reports variation from *abnormally large* (it suggests errors in mapping one identity onto another) to *abnormally small* (it suggests that complex movements and expressions are not captured).

**Three facts people mix up:**

1. **ArcFace measures; XGBoost decides.** ArcFace (③) was trained to recognise people and knows nothing about deepfakes. XGBoost (⑥) is the only part we trained.
2. **The shape matters, not just "less similar".** Real videos dip too, so we use 9 numbers instead of one cut-off.
3. **Box ⑦ is not a step for a new video.** Boxes ① to ⑥ analyse a video. Box ⑦ tells us how good the detector is.

**The data:** 300 FaceForensics++ videos at compression level C23: 150 originals and 150 deepfakes made from them with the "Deepfakes" face-swap method. 296 are used.

---

## Box ① Video to frames

### The idea
A video is a flipbook: still pictures (**frames**) shown quickly. **fps** is frames per second. A 300-frame clip at 25 fps lasts 300 ÷ 25 = 12 seconds.

### How it works
![A row of six drawn frames decoded one after another](images/1-frames.svg)

One frame is a block of numbers: height × width × 3 colours, each from 0 to 255 (`uint8`). OpenCV orders the colours **blue, green, red** (BGR).

A video file does not store every frame in full. It stores some complete **key frames** and, for the others, mostly what changed. **Decoding** rebuilds the complete pictures. Compression also throws away fine detail. "C23" names the FaceForensics++ compression level.

### Our code: [video.py](../../src/deepfake_detector/video.py)

```python
while True:
    ok, frame = self._capture.read()  # decode the next frame
    if not ok or frame is None:
        break  # end of the video
    yield index, np.asarray(frame, dtype=np.uint8)  # hand over ONE frame
    index += 1
    self.frames_decoded = index
```

| Choice | Why |
|---|---|
| Every frame, none skipped | More frames give more pairs in box ④. |
| Original size | The detector in box ② resizes for itself. |
| One frame at a time (`yield`) | A 720p frame is 1280 × 720 × 3 ≈ 2.8 MB; 470 of them would be about 1.3 GB. |
| Count what was decoded | The count stored in the file can be wrong. |
| `with Video(path) as video:` | Closes the file even after an error, so a temporary upload can be deleted (Windows will not delete an open file). |

### On our data
**154,058 frames** decoded from 300 videos.

### Check yourself
1. *Why not load the whole video?* Memory: streaming needs about one frame at a time.
2. *Why can our frame count differ from the file's?* We count the frames actually decoded.

---

## Box ② Frame to face

### The idea
Turn each frame into **one usable face**, or drop the frame and record why.

```mermaid
flowchart TD
    F([Frame]) --> A{"Any face found?"}
    A -- no --> N["drop: no_face"]
    A -- yes --> L["Take the largest face"]
    L --> S{"Score at least 0.6?"}
    S -- no --> W["drop: low_score"]
    S -- yes --> H{"Head within 25° / 20° / 20°?"}
    H -- no --> X["drop: pose"]
    H -- yes --> K([Keep: go to box ③])
```

### How it works

**The model pack.** We use InsightFace **`buffalo_l`** (the last letter is a lowercase L). We load three ready-made models from it and trained none of them:

| Model file | Job | Box |
|---|---|---|
| `det_10g.onnx` (SCRFD-10G) | find faces: box, score, 5 keypoints | ② |
| `1k3d68.onnx` (3D landmarks) | 68 points in 3D → head angles | ② |
| `w600k_r50.onnx` (ArcFace ResNet-50, trained on WebFace600K) | face → 512 numbers | ③ |

**Step 1: find faces.** The detector works on a 640 × 640 input. It returns no face scoring below 0.5, so such a frame counts as `no_face`.

**Step 2: take the largest.** Width × height of each box; the biggest wins. Switching between two people would look like an unstable identity.

**Step 3: check the score.** At least **0.6**. Faces below 0.5 are already gone, so `low_score` covers scores from 0.5 up to, but not including, 0.6. This limit is our contract value; the paper gives no such number in its preprocessing steps.

**Step 4: check the head pose.** The 3D landmark model places 68 points on the face and InsightFace works out three angles:

| Angle | Movement | Limit (same as the paper) |
|---|---|---|
| Pitch | nodding up or down | 25° either way |
| Yaw | turning left or right | 20° either way |
| Roll | tilting towards a shoulder | 20° either way |

![Drawn heads showing pitch (nodding), yaw (turning) and roll (tilting) with their limits](images/2-pose.svg)

A turned head shifts ArcFace's numbers even for a real person, so these frames would add instability that has nothing to do with a swap.

**Two sets of points, two jobs:**

| | 5 keypoints | 68 3D landmarks |
|---|---|---|
| Come from | the face detector | `1k3d68.onnx` |
| Used for | aligning the face for ArcFace | head angles, then not used again |

**Alignment** uses the 5 keypoints to rotate, scale and shift the face to a standard 112 × 112 picture. It removes "where" and "how big", leaving "who". It happens inside the ArcFace call.

### Our code
[filters.py](../../src/deepfake_detector/filters.py) checks in this order; the first failure is the reason (shortened here):

```python
if face is None:
    return NO_FACE
if face.det_score < MIN_DET_SCORE:
    return LOW_SCORE  # 0.6
if abs(pitch) > 25 or abs(yaw) > 20 or abs(roll) > 20:
    return POSE
return None  # keep the frame
```

`analyse()` in [faces.py](../../src/deepfake_detector/faces.py) runs the detector on every frame, the pose model only on the largest face, and ArcFace only on frames that pass.

### On our data

| | Frames | Share |
|---|---:|---:|
| Decoded | 154,058 | 100 % |
| `no_face` | 9 | 0.006 % |
| `low_score` | 153 | 0.1 % |
| `pose` | 8,022 | 5.2 % |
| **Kept** | **145,874** | **94.7 %** |

A video needs at least **50 kept frames**. Four videos (3 originals, 1 deepfake) have fewer and are excluded. The median video keeps 448 frames over all 300 videos, or 451 over the 296 used.

### Differences from the paper ([ADR-001](../status/adr/ADR-001-insightface-buffalo-l.md))

| Paper | Ours |
|---|---|
| Dlib finds faces | SCRFD from `buffalo_l` |
| Dlib and OpenCV `solvePnP` for head pose | 3D landmark model from `buffalo_l` |
| MediaPipe Holistic drops covered faces (hand, object) | no occlusion filter |

We have not measured what the missing occlusion filter costs.

### Check yourself
1. *A face scores 0.55. What happens?* Dropped as `low_score`.
2. *Yaw is 30°?* Dropped as `pose`.
3. *Score 0.55 **and** yaw 30°?* `low_score`, because it is checked first.
4. *Which model gives the head angles?* The 3D landmark model, `1k3d68.onnx`.

---

## Box ③ Face to 512 numbers (ArcFace)

### The idea
ArcFace turns a face into **512 numbers** that describe *who* it is: a **face embedding**. Think of it as an arrow in a space with 512 directions.

- Same person → arrows point nearly the same way.
- Different people → arrows point different ways.

### How it works

![Left: arrows of two people form two separate clusters. Right: a photo at 30 degrees is scored as if at 58.6 degrees during training (made up)](images/3-arcface.svg)

**How it learned.** ArcFace was trained as a "which person is this?" classifier on very many photos. Photos of one person in different light and with different expressions all had to land together, so the network learned to rely less on light and expression. It does not ignore them perfectly, so even real videos never score exactly 1.0 between frames.

**The "Arc": an angular margin.** Training makes the task harder on purpose. Take a photo 30° away from its person's centre, with ArcFace's published margin of 0.5 radians (28.6°):

| Training rule | Score | Effect |
|---|---:|---|
| Without a margin | cos 30° = 0.87 | looks good already; little correction |
| With the margin | cos(30° + 28.6°) = 0.52 | still poor; strong correction |

The result is a tight cluster per person. We use the trained model; we do not train it.

**Unit length.** Only the direction matters, so we divide each vector by its own length. Every arrow then has length 1. *Made-up* example with 2 numbers: (3, 4) has length 5 and becomes (0.6, 0.8).

### Our code: [faces.py](../../src/deepfake_detector/faces.py)

```python
self._rec.get(frame, face)  # align, then ArcFace
return FrameResult(None, observation, unit(face.embedding))  # make the length 1
```

`unit()` calculates in float64, stores float32, and refuses a zero vector because it has no direction.

### Size and privacy
One embedding is 512 × 4 bytes ≈ 2 KB; 310 frames are about 635 kB. An embedding is **biometric data**: it can match a person across photos. Embeddings therefore never leave the computer, never go into git and never appear in logs.

### Check yourself
1. *Why discard the length?* Identity is in the direction.
2. *ArcFace never saw a deepfake in its training task. How does it help?* It is a ruler for identity. We look at how its measurements vary over a video.

---

## Box ④ Pairwise similarity

### The idea
Compare **every kept frame with every other kept frame** and give each pair one score.

### How it works

**Cosine similarity.** Multiply the numbers of two vectors pair by pair and add them up (the **dot product**). With length-1 vectors, this equals the cosine of the angle between them.

| Score | Meaning |
|---|---|
| near 1 | almost the same direction: same identity |
| near 0 | unrelated |
| negative | pointing apart |

*Made-up* example: (1, 0) and (0.8, 0.6) give 1 × 0.8 + 0 × 0.6 = **0.8**.

**Why all pairs?** Neighbouring frames only show quick jitter. All pairs also show slow drift and separate "good" and "bad" stretches. A few odd frames pair with every good frame, so they become a visible group.

**How many pairs?** N(N − 1) / 2:

| Frames N | Pairs |
|---:|---:|
| 50 (our minimum) | 1,225 |
| 310 | 47,895 |
| 448 (our median) | 100,128 |
| 4,000 | 7,998,000 |

### Our code: [features.py](../../src/deepfake_detector/features.py)

```python
gram = e @ e.T  # all dot products at once: an N × N table
rows, cols = np.triu_indices(n, k=1)  # cells above the diagonal
return gram[rows, cols].astype(np.float64)
```

| Part of the N × N table | Keep? | Why |
|---|---|---|
| Diagonal | no | a frame with itself is always 1 |
| Below the diagonal | no | a copy of the part above |
| Above the diagonal | **yes** | every real pair exactly once |

![Made-up 8 by 8 table of similarity scores; only the 28 cells above the diagonal are used and frame 5 scores low with every other frame](images/4-pairs.svg)

For 3 frames A, B, C that leaves AB, AC and BC: 3 × 2 / 2 = 3 pairs. The code first checks that every vector has length 1; otherwise the dot product would not be the cosine.

The paper writes the similarity as an inverse cosine but gives its range as −1 to 1; our spec uses the dot product.

### Check yourself
1. *How many pairs from 100 frames?* 100 × 99 / 2 = 4,950.
2. *Why would the diagonal be harmful?* It adds N perfect scores that say nothing about the video.

---

## Box ⑤ Nine statistics

### The idea
Videos give lists of different lengths, but the classifier needs the same number of inputs every time. So we describe the **shape** of each pile of scores with exactly 9 numbers.

### How it works

| # | Feature | Question it answers |
|---:|---|---|
| 0 | `mean` | How high is the pile on average? |
| 1 | `variance` | How spread out is it? |
| 2 | `skewness` | Is it lopsided? Negative = longer tail towards low scores |
| 3 | `kurtosis` | How heavy are its tails? A normal bell curve gives 0 |
| 4 | `p25` | Which score has 25 % of the pairs below it? |
| 5 | `p50` | Which score is in the middle (the median)? |
| 6 | `p75` | Which score has 75 % of the pairs below it? |
| 7 | `var_mean_ratio` | How big is the spread compared with the average? |
| 8 | `kurt_var_ratio` | How heavy are the tails compared with the spread? |

![Three made-up piles: steady, with a long low tail, and with two bumps; the mean alone does not describe the shape](images/5-shapes.svg)

**Worked example** (*made up*, four scores: 0.5, 0.9, 0.9, 0.9):

| Feature | Calculation | Value |
|---|---|---:|
| mean | (0.5 + 0.9 + 0.9 + 0.9) / 4 | 0.80 |
| variance | (0.09 + 0.01 + 0.01 + 0.01) / 4 | 0.03 |
| standard deviation | √0.03 (a helper, not a feature) | 0.173 |
| skewness | average of (distance from mean ÷ standard deviation)³ | −1.15 |
| kurtosis | the same with the 4th power, minus 3 | −0.67 |
| p25, p50, p75 | from the sorted list | 0.8, 0.9, 0.9 |
| var_mean_ratio | 0.03 / 0.80 | 0.0375 |
| kurt_var_ratio | −0.67 / 0.03 | about −22 |

One low score makes the skewness clearly negative: cubing keeps the sign and enlarges far-away values.

**Why the ratios?** A spread can mean something different around an average of 0.95 than around 0.85. A ratio compares them. `kurt_var_ratio` can become very large when the variance is tiny. Trees cope with this, because they only compare a value with a threshold.

### Our code: [features.py](../../src/deepfake_detector/features.py)
The formulas are fixed (population variance, biased skewness and kurtosis, linear percentiles), so training, app and notebook agree. A video gets **no features** when:

| Status | When |
|---|---|
| `not_enough_frames` | fewer than 50 kept frames |
| `degenerate_distribution` | all scores equal, mean 0, or any of the 9 values not finite |

### On our data
Median over the used videos of each class:

| Feature | Real (147) | Deepfake (149) |
|---|---:|---:|
| `mean` | 0.846 | 0.827 |
| `variance` | 0.00245 | 0.00416 |
| `skewness` | −0.16 | −0.52 |
| `kurtosis` | 0.45 | 0.29 |
| `p25` | 0.813 | 0.789 |
| `p50` | 0.848 | 0.835 |
| `p75` | 0.878 | 0.873 |
| `var_mean_ratio` | 0.0029 | 0.0052 |
| `kurt_var_ratio` | 203 | 90 |

![Dot per video for variance and skewness; deepfakes tend to higher variance and lower skewness but the classes overlap](images/5-real-data.svg)

Typical deepfakes here are **more spread out** and have a **longer tail of low scores**. These are medians: the classes overlap, so no single feature settles it.

### Check yourself
1. *Two videos have the same mean; one has three times the variance. Which is more suspicious?* In our data the more spread-out one, as a tendency only. The paper also finds fakes that vary abnormally *little*.
2. *Why not feed all 47,895 scores to the classifier?* The number differs per video, and 296 videos are far too few for so many inputs.

---

## Box ⑥ XGBoost

### The idea
Learn a rule from 296 rows × 9 numbers (plus the answer: 0 = real, 1 = deepfake) that gives a new video a probability.

### How it works

**One tree** is a chain of yes/no questions (*made-up* thresholds):

```mermaid
flowchart TD
    Q1{"skewness below −1.2?"} -- yes --> Q2{"variance above 0.004?"}
    Q1 -- no --> C["−0.6 (towards real)"]
    Q2 -- yes --> A["+0.8 (towards deepfake)"]
    Q2 -- no --> B["+0.1"]
```

**Boosting** adds trees one after another, each correcting what the earlier ones still get wrong. The scores are added up, and the logistic curve turns the total into a probability:

| Total score | Probability of deepfake |
|---:|---:|
| −0.62 | 35 % |
| 0 | 50 % |
| +0.62 | 65 % |

**Settings** (the paper's reported values, not tuned on our data):

| Setting | Value | Meaning |
|---|---:|---|
| `n_estimators` | 100 | at most 100 trees |
| `learning_rate` | 0.1 | each tree makes a small correction |
| `max_depth` | 6 | at most 6 questions in a row |
| `min_child_weight` | 1 | very small leaves need enough evidence |
| `subsample` | 0.8 | each tree sees 80 % of the rows |
| `colsample_bytree` | 0.8 | each tree sees about 80 % of the features |
| `gamma` | 0.1 | a split must help enough to be worth it |
| `reg_lambda` | 1.0 | keeps leaf scores moderate |

Most of these limit **overfitting**: memorising the training videos instead of learning a pattern.

**Early stopping.** About 20 % of each training part (whole identity groups) is held back as validation data. After 10 trees in a row without improvement, training stops and the best point is used.

| Fold | 0 | 1 | 2 | 3 | 4 | Median |
|---|---:|---:|---:|---:|---:|---:|
| Trees at the best point | 33 | 16 | 19 | 28 | 17 | **19** |

The final model is trained on all 296 videos with exactly **19 trees**.

### Our code: [training.py](../../src/deepfake_detector/training.py)
`fit_with_early_stopping` (inside a fold), `final_n_estimators` (the median), `train_final` (the shipped model), `gain_importance` (below).

### Which features the model uses
**Gain** measures how much a feature's splits improve predictions:

| Feature | Share | Feature | Share | Feature | Share |
|---|---:|---|---:|---|---:|
| `skewness` | 21.3 % | `var_mean_ratio` | 11.9 % | `p75` | 8.2 % |
| `variance` | 14.8 % | `p25` | 9.7 % | `mean` | 6.8 % |
| `p50` | 13.1 % | `kurt_var_ratio` | 8.4 % | `kurtosis` | 5.9 % |

Gain shows what the model **used**, not what causes a deepfake. `p50` alone scores 44.9 %, no better than guessing, yet ranks third: it appears useful only in combination.

![Left: logistic curve from total tree score to probability. Right: gain per feature, skewness first at 21.3 percent](images/6-model.svg)

### The same as the paper?
The classifier, the 9 features and every reported setting are. Two differences: the paper tuned with 5-fold grouped cross-validation on its training set (optimising weighted F1), while we reused its values; and our final tree count comes from our own folds.

### Check yourself
1. *Why a small learning rate?* No single tree dominates, so one tree's mistakes matter less.
2. *Why not stop using the test fold?* Then the test data would influence the model, and the score would look too good.

---

## Box ⑦ Fair testing

### The idea
A score counts only if the model is tested on videos **and people** it has never learned from.

### How it works

**Cross-validation.** Split the videos into 5 **folds**. Train on 4, test on the fifth, and repeat until each fold has been the test once.

![Five rounds; each of the five folds is the test fold once](images/7-folds.svg)

**Leakage, and why we group by person.** A fake named `006_002` shows the target video `006` with the face of source `002`. If `006` were in training and `006_002` in testing, the model could recognise the *person or scene* instead of the swap. So all videos linked by a shared identity form one **group** and stay together:

```mermaid
flowchart LR
    subgraph G["one identity group: always in the same fold"]
        A["006<br/>original"] --- F["006_002<br/>fake: scene 006, face 002"]
        F --- B["002<br/>original, if present"]
    end
```

The links can form chains. Our 296 videos form **143 groups**. `StratifiedGroupKFold` keeps groups whole while keeping real and deepfake balanced, and `check_no_group_leakage` stops with an error if a group is ever split.

**Two levels of splitting:**

| Split | Purpose |
|---|---|
| Outer 5 folds | the reported scores |
| Inner split inside each training part | early stopping only |

**The five scores** (a deepfake is the "positive" class; the cut-off is 50 %):

| Score | Question |
|---|---|
| Accuracy | What share of all answers is right? |
| Precision | When it says deepfake, how often is it right? |
| Recall | What share of the deepfakes does it find? |
| F1 | One number that balances precision and recall |
| ROC AUC | How often does a random deepfake get a higher probability than a random real video? |

### Our results

| Score | Mean ± std over 5 folds |
|---|---:|
| Accuracy | **77.7 ± 3.6 %** |
| Precision | 77.2 ± 5.4 % |
| Recall | 80.5 ± 12.1 % |
| F1 | 78.1 ± 4.9 % |
| ROC AUC | 85.2 ± 2.3 % |

| True ↓ / predicted → | Real | Deepfake |
|---|---:|---:|
| **Real** | 110 | 37 |
| **Deepfake** | 29 | 120 |

Reading this **confusion matrix**, with all folds pooled:
- accuracy = (110 + 120) / 296 = 77.7 %
- recall = 120 / 149 = 80.5 %
- precision = 120 / 157 = 76.4 %. This differs slightly from 77.2 % because that one averages the 5 folds.
- 37 of 147 real videos (25 %) are wrongly called deepfake.

**± is the spread between folds.** Each fold has about 59 test videos, so one video moves its accuracy by about 1.7 points. Recall varies most because each fold has only about 30 deepfakes.

### Two extra studies ([studies.py](../../src/deepfake_detector/studies.py))

**Learning curve:** does more training data help?

| Training videos (mean) | 48 | 95 | 142 | 190 | 237 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 73.4 % | 75.1 % | 77.5 % | 78.1 % | 77.7 % |

It is **flat** at the end, so a few more videos *of this kind* may not help much. It says nothing about far more data, longer videos or different data.

![Left: confusion matrix 110, 37, 29, 120. Right: learning curve from 73.4 to 77.7 percent](images/7-results.svg)

**All 511 feature combinations:** 2⁹ − 1 ways to choose from 9 features. The best reaches 80.4 ± 3.1 %, and `p50` alone is last at 44.9 ± 5.5 %. We still use all 9: picking the best of 511 is partly luck (**selection bias**), and the 2.7-point difference is smaller than the spread between folds.

### Limitations
- One face-swap method and one compression level.
- Short clips and a small dataset.
- No occlusion filter, and different face tools from the paper's.
- No tuning on our data.
- The face models can differ slightly between CPU and GPU. One borderline video gave 43 % on a CPU and 50 % on a GPU.

### Check yourself
1. *Why not split the videos at random?* The same person could land in training and test.
2. *AUC is 85 % but accuracy 78 %. How?* AUC judges the ranking over all cut-offs; accuracy judges one cut-off.
3. *Is 77.7 % enough for a verdict on one video?* No. That is why the app gives an estimate with caveats.

---

## From result to app
The app runs boxes ① to ⑥ on an uploaded video of up to 6,000 frames, on your own computer, then deletes the upload.

| Shown probability | Lean |
|---|---|
| below 35 % | leans towards real |
| 35 to 65 % | uncertain |
| above 65 % | leans towards deepfake |

![Scale from 0 to 100 percent: leans towards real below 35, uncertain 35 to 65, leans towards deepfake above 65](images/8-lean.svg)

It never says only REAL or FAKE. A result of 50 % means that the model cannot tell. It does not mean half the video is fake.

---

## Our result and the paper's

| Setting | Frames per video | Accuracy |
|---|---:|---:|
| Paper, FaceFusion | 4,000 | 96.2 % |
| Paper, FaceFusion | 500 | 89.5 % |
| Ours, FF++ Deepfakes | 448 kept (median of all 300) | 77.7 ± 3.6 % |

![Accuracy by frames per video for the paper, and our single result at 448 frames](images/9-paper.svg)

**We do not know the exact cause of the gap**, because we did not test the causes separately. These differ, in no order of importance:

- dataset and face-swap method;
- amount of data (the paper trains on 116 people with 12.0 hours of real and 7.4 hours of face-swap video);
- video length (close to the paper's 500-frame setting, so length alone probably does not explain the gap);
- compression;
- face tools and occlusion filter.

Two paper results that are easy to misuse:
- **71.6 %** is its model on lower-bitrate video than it was trained for. Retrained on mixed bitrates it reaches 94.9 %. We train and test on the same compression level, so this drop does not explain our score.
- **48.3 %** is its FaceFusion-trained model on Celeb-DF-v2. Retrained on Celeb-DF it reaches **99.1 %**, so different data alone does not have to mean a low score.

---

## Numbers to remember

| Number | Meaning |
|---|---|
| 300 → 296 | videos → used videos (147 real, 149 deepfake) |
| 154,058 → 145,874 | frames decoded → kept |
| 50 | minimum kept frames per video |
| 25° / 20° / 20° | pitch / yaw / roll limits |
| 512 | numbers in one embedding |
| N(N − 1) / 2 | pairs from N frames |
| 9 | statistics per video |
| 19 | trees in the final model |
| 143 | identity groups |
| 77.7 ± 3.6 % | accuracy |
| 85.2 ± 2.3 % | ROC AUC |

## Glossary

| Term | Meaning |
|---|---|
| Alignment | moving a face to a standard position and size, using 5 keypoints |
| ArcFace | the face-recognition model that makes embeddings |
| `buffalo_l` | the InsightFace model pack for boxes ② and ③ |
| Cosine similarity | how alike two embeddings are, from −1 to 1 |
| Embedding | the 512 numbers describing a face's identity |
| Fold | one of the 5 parts in cross-validation |
| Gain | how much a feature's splits improve the model |
| Identity group | all videos linked by a shared person |
| Landmark | a marked point on a face (here 68, in 3D) |
| Leakage | test information slipping into training |
| Overfitting | memorising the training data instead of learning the pattern |
| Pose | the head's pitch, yaw and roll |
| Skewness / kurtosis | lopsidedness / tail heaviness of the pile |
| Unit length | scaled so that the vector's length is 1 |
| XGBoost | a classifier that adds up many small trees |

More terms: [presenter's guide, section 7](presentation-notebook-guide.md#7-glossary).
