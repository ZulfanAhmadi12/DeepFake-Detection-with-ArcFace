# Presenter's guide to the notebook

**For:** anyone presenting `notebooks/deepfake_detection_walkthrough.ipynb` to a professor or class, especially if you did not build the project.
**Goal:** by the end you can run the notebook, explain every section in your own words, and answer the usual questions.
**Time to read:** about 30 minutes. Presenting takes 10–15 minutes.

The notebook itself also explains each section in its text cells. This guide adds the background, what to say, and the answers to likely questions.

---

## 1. The project in one minute

**The question:** is this video of a talking person real, or has the face been swapped (a "deepfake")?

**The idea** (from Norman & Farid, *Detecting Deepfake Talking Heads from Facial Biometric Anomalies*, WACV 2026): in a real video, the face is the same person in every frame. A face swap is made frame by frame, so the identity "wobbles" slightly from frame to frame. We measure that wobble with a face-recognition model and let a classifier learn what real wobble and fake wobble look like.

**The data:** 300 videos from FaceForensics++ (FF++): 150 real videos and 150 deepfakes made from them with FF++'s "Deepfakes" face-swap method, at compression level C23.

**The result:** 77.7 % accuracy in a fair test. The paper reports 89.5–96.2 % on webcam videos from a different generator. Section 6 explains the gap.

## 2. The 7 steps (learn these first)

Every part of the notebook belongs to one of these steps. Each step uses only what the step before it produced.

| Step | What happens | Plain-words picture |
|---|---|---|
| ① Frames | Read every frame (still picture) of the video. | A video is a flipbook: about 25–30 pictures per second. |
| ② Faces | Find the largest face in each frame. Drop frames with no face, an unclear face, or a head turned too far. | Keep only photos where the person looks roughly at the camera. |
| ③ ArcFace | Turn each face into 512 numbers that describe *who* it is (a "face embedding"). | A fingerprint of the identity. Two photos of the same person give almost the same 512 numbers. |
| ④ Similarity | Compare every kept frame with every other kept frame. | 450 frames → about 100,000 pairs, each with a score from −1 to 1 (1 = same identity). |
| ⑤ 9 statistics | Describe the pile of similarity scores with 9 numbers. | The *shape* of the pile: where it sits, how spread out it is, whether it has a tail. |
| ⑥ XGBoost | A classifier turns the 9 numbers into a probability of "deepfake". | Many small yes/no questions ("is skewness below X?") added up. |
| ⑦ Evaluation | Test the classifier fairly. | Never test on a person the model has seen in training. |

**Two facts people often mix up:**
- **ArcFace measures; XGBoost decides.** ArcFace (step ③) knows nothing about deepfakes. It was trained only to recognise people. XGBoost (step ⑥) is the part that learned real versus fake.
- **The giveaway is the shape, not just "less similar".** A real video can dip too: a head turn, a lighting change. A face swap tends to add a *tail* of oddly dissimilar pairs. That is why we use 9 shape numbers and a classifier instead of one cut-off.

## 3. Before you present

### 3.1 Set up once (about 15–30 minutes, mostly downloads)

Follow the README section **"Install and run"** for Windows or macOS, then:

```powershell
uv run python -m deepfake_detector.detector fetch
```

This downloads the trained model and the feature table (the 9 numbers per video) from the project's GitHub Release and checks their fingerprints (SHA-256). You do **not** need the videos or the dataset.

### 3.2 Open the notebook

From the project folder:

```powershell
uv run jupyter lab
```

The browser opens. In the left panel, open `notebooks/deepfake_detection_walkthrough.ipynb`.

### 3.3 Run it before the audience arrives

Choose **Run → Run All Cells** and wait until the last cell has run. Part A prints its own run time: seconds on most computers, or 2–5 minutes more if you switched on the feature-combination study. Then scroll to the top and present by scrolling down.

> **Want to see the results without installing anything?** A copy of the notebook with all Part A results is in `notebooks/deepfake_detection_walkthrough_results.ipynb`. GitHub shows it directly in the browser. It is read-only; you cannot change settings there.

### 3.4 If something goes wrong during the talk

| Symptom | What to do |
|---|---|
| The Setup cell stops with "The detector files are not ready" | Run the `detector fetch` command it prints, then run Setup again. |
| You restarted the kernel, or a cell says `NameError` | Run the **Settings** cell, then **Setup**, then the part you want from its first cell. |
| `import deepfake_detector` fails | In JupyterLab, choose **Kernel → Change Kernel** and pick the one from the project's `.venv`. |
| A number differs from this guide and an assertion fails | Run `uv sync` (a different library version can change results), then Run All again. |

### 3.5 Two rules you must keep

1. **Never show a face or a frame.** Do not add a cell that displays images from a video. Videos of real people are biometric data, and the FaceForensics++ licence does not allow sharing them.
2. **Do not commit the notebook after running it.** JupyterLab saves results into the file automatically. Before any `git commit`, choose **Edit → Clear Outputs of All Cells** and save, or run `git restore notebooks/deepfake_detection_walkthrough.ipynb`.

## 4. Section by section: what it shows and what to say

### Title and Settings

**Say:** "This notebook reproduces a WACV 2026 deepfake detector. Part A retrains and evaluates it live from 9 numbers per video, Part B runs it on one video, and Part C shows how it was built."

The **Settings** cell has two switches:
- `RUN_SUBSET_STUDY`: `True` also tests all 511 combinations of the 9 features (section A6).
- `VIDEO_PATH`: a video file you are allowed to use turns on Part B. Leave it as `""` to skip.

### Setup

**Shows:** ✔ lines confirming the model and feature table are exactly the published files. It also says that Part A always runs on the processor (CPU), and whether a GPU is offered for Part B (Part B then reports what it really uses).
**Say:** "Before anything runs, the notebook checks the files' fingerprints, so we know we are using the exact model described in the report."

### A1. The data (steps ① and ②)

**Shows:** a table of videos per class (296 used: 147 real and 149 deepfake; 4 excluded) and why videos were excluded (fewer than 50 usable frames). Then a histogram of usable frames per video.
**How to read the chart:** each bar counts videos. The median video keeps **448 usable frames** (the median over all 300 videos, including the 4 excluded ones). The chart's right-hand line marks 2,000 frames, from where the paper reports its highest accuracies (94.7–96.2 %).
**Say:** "The data is balanced, and exclusions follow a fixed rule. Our median of 448 usable frames is close to the paper's 500-frame setting (89.5 %), so length alone probably does not explain our lower accuracy; the data and generator differ too."

### A2. The 9 features (step ⑤)

**The 9 numbers**, all computed from the pile of similarity scores of one video:

| Feature | Meaning in plain words |
|---|---|
| `mean` | The average similarity. |
| `variance` | How spread out the scores are. |
| `skewness` | Whether one tail is longer. Negative = a tail towards *low* similarity. |
| `kurtosis` | How heavy the tails are compared with a bell curve. |
| `p25`, `p50`, `p75` | The value below which 25 %, 50 % and 75 % of scores fall (`p50` is the median). |
| `var_mean_ratio` | variance ÷ mean. |
| `kurt_var_ratio` | kurtosis ÷ variance. |

**Shows:** 9 small dot plots. Each dot is one video, blue = real and orange = deepfake, with a black median line. Each panel's title says whether deepfakes are higher or lower on that feature.
**How to read it:** look for panels where the two colours sit apart. They never fully separate, and the chart title says so.
**Say:** "No single number separates real from fake. That is why the paper combines all 9 in a classifier. The lower tail of the similarity pile (skewness, p25, variance) is where face swaps leave their glitches."

### A3. Fair evaluation (step ⑦)

**The problem it solves:** a deepfake shows one person's body (the *target*) with another person's face (the *source*). So the same people appear in several videos. If person X is in both training and test videos, the model can score well by recognising X instead of spotting the deepfake. That is a form of cheating called **data leakage**.

**The fix:** videos that share any person are linked into one **identity group** (143 groups). A group is never split, so all its videos are either trained on or tested, never both.

**Shows:** the number of groups, the largest group and its members, a ✔ line proving that no group is in two folds, and a table of the 5 folds.
**Say:** "The split is grouped by person and balanced by class. The ✔ line is computed, not assumed. Without it, the accuracy would look better than it really is."

### A4. Training live (steps ⑥ and ⑦)

**What happens:** **5-fold cross-validation.** The videos are split into 5 parts (folds). The model is trained 5 times; each time one fold is held back for testing and the other 4 are used for training. Every video is tested exactly once, by a model that never saw its people.

**The scores** (deepfake counts as "positive"):

| Score | Question it answers | Our result |
|---|---|---|
| Accuracy | What share of videos were labelled correctly? | 77.7 ± 3.6 % |
| Precision | Of the videos called deepfake, how many were? | 77.2 ± 5.4 % |
| Recall | Of the deepfakes, how many were found? | 80.5 ± 12.1 % |
| F1 | One number balancing precision and recall. | 78.1 ± 4.9 % |
| ROC AUC | How well the probabilities rank deepfakes above real videos (0.5 = guessing, 1.0 = perfect). | 85.2 ± 2.3 % |

"±" is the standard deviation over the 5 folds: how much the result moves from fold to fold.

**The confusion matrix**, all 296 test predictions together:

| | predicted real | predicted deepfake |
|---|---:|---:|
| real video | 110 ✔ | 37 ✘ (false alarm) |
| deepfake video | 29 ✘ (missed) | 120 ✔ |

**The key line:** "✔ reproduced live". The notebook checks that the scores it just computed equal the scores stored with the published model, to within 0.000000001. If they didn't, the notebook would stop instead of showing different numbers.

**Say:** "We just retrained the detector from scratch and got exactly the published numbers. With about 59 test videos per fold, one video moves a fold's accuracy by about 1.7 points, so small differences are noise."

### A5. The final model (step ⑥)

**What happens:** the model the app uses is trained once on all 296 videos, with 19 trees (the median best number from the 5 folds). The notebook trains it again and checks that it gives the same probability as the published model file for every video.
**Say:** "The model is not a black box: anyone can rebuild it from the published numbers in seconds and get identical results."

### A6. Comparison with the paper, learning curve and feature importance

**Comparison table:**

| Setting | Frames per video | Accuracy |
|---|---|---:|
| Paper, Table 1 (FaceFusion generator) | 500 | 89.5 % |
| Paper, Table 1 | 4,000 | 96.2 % |
| Paper, Table 2 (all generators) | – | 94.9 % |
| This reproduction (FF++ Deepfakes) | 448 usable (median) | 77.7 ± 3.6 % |

**Learning curve:** accuracy as the model gets more training videos (from about 48 to about 237). It rises from 73.4 % to about 78 % and then **flattens**. More videos *of this kind* would probably not help much; longer videos probably would.

**Feature importance:** which features the final model relies on, measured by *gain* (how much the splits on a feature improve predictions). Skewness is first at 21.3 %, then variance (14.8 %) and the median `p50` (13.1 %).

**Optional, the 511-combination study** (`RUN_SUBSET_STUDY = True`): with 9 features, each in or out, there are 2⁹ − 1 = 511 possible teams of features. Each team is evaluated with the same fair 5-fold test, and the best and worst 10 are shown. The best team reaches 80.4 %; `p50` alone is the worst at 44.9 %.

**Say:** "We are below the paper. Our clips are about as long as its 500-frame setting, which reached 89.5 %, so length alone probably does not explain the gap. The dataset, generator, amount of data and face pipeline also differ, and we did not test them separately. The learning curve flattens, so more clips of this kind may not help much. Skewness, the lopsidedness of the similarity pile, carries the most signal."

### Part B (optional): one video live (steps ① to ⑥)

**When to use it:** only with a video you are allowed to use, such as your own recording, or an FF++ file if you have the dataset under its licence. Set `VIDEO_PATH` in Settings, then run Settings, Setup and Part B. A one-minute video takes about a minute with a GPU and several minutes without.

**Shows:**
- The estimate, written exactly as the app writes it: a probability, a plain-words lean, and "an estimate, not a verdict".
- Notes on when to trust it less: short video, many dropped frames, an unfamiliar generator.
- A table of frames kept and dropped, by reason.
- A histogram of this video's similarity scores.
- The 9-feature dot plots again, with this video as a **black diamond** among the training videos.

**Reading the probability:**

| Shown percent | Lean |
|---|---|
| below 35 % | leans real |
| 35–65 % | uncertain |
| above 65 % | leans deepfake |

**Say:** "The tool never says just REAL or FAKE. It gives a probability with its reasons and limits. A real video usually shows one tight peak near the top of the histogram; a face swap often adds a lower tail."

**Privacy:** Part B never shows or saves a frame or face, and never prints the file's path. Everything stays on the computer.

### Part C: how it was built

**Shows:** the plan → implement → review → QA process, the 7 plans and what each delivered, and the evidence: more than 300 automated tests, a written review for every plan, the live reproduction in Part A, and privacy by design.
**Say:** "The method is the paper's. Our contribution is a careful, checkable reproduction with honest limits."

## 5. A 12-minute running order

| Minutes | Section | Main point |
|---|---|---|
| 0–2 | Title, 7 steps | The identity-wobble idea; ArcFace measures, XGBoost decides. |
| 2–3 | Setup, A1 | Verified files; balanced data, clips near the paper's 500-frame setting. |
| 3–5 | A2 | No single feature separates; the shape of the pile matters. |
| 5–7 | A3 | Grouping by person prevents leakage. |
| 7–9 | A4, A5 | 77.7 % accuracy, reproduced live, identical model. |
| 9–11 | A6 | Below the paper, and why; skewness leads. |
| 11–12 | Part C (or Part B if time) | Honest limits; how it was checked. |

## 6. Questions the professor may ask

**Why is your accuracy lower than the paper's?**
We do not know the exact cause, because we did not test the causes one by one. Several things differ from the paper, and we do not rank them:

- **Data and generator.** The paper's main results use DeepSpeak (people speaking in front of their web camera) with FaceFusion swaps. We use FaceForensics++ C23 with its older "Deepfakes" method.
- **Amount of data.** The paper trains on 116 people with 12.0 hours of real and 7.4 hours of face-swap video. We have 296 short videos in total.
- **Video length.** Our median is 448 usable frames, and clips vary. The paper's best results use thousands of frames; its 500-frame result is 89.5 %.
- **Compression.** Our videos are compressed (C23). This may blur small differences, but we did not measure it.
- **Our pipeline.** We use InsightFace `buffalo_l` for detection, head pose and ArcFace, where the paper uses Dlib, OpenCV and ArcFace, and we have no occlusion filter (ADR-001).

**The paper gets 89.5 % with only 500 frames. Why can't you, with 448?**
The lengths are close, so length alone probably does not explain the 12-point gap. The other differences above are possible causes. Different data on its own is not a full explanation either: the paper's model falls to 48.3 % on Celeb-DF-v2 when trained on FaceFusion, but reaches 99.1 % when retrained on Celeb-DF. Likewise, its drop to 71.6 % at lower bitrates comes from training and testing on different quality, while we train and test on the same C23 quality, so it does not explain our score. The test method differs too: the paper's data has separate training, testing and validation people (116, 25 and 25), while ours is the average of 5 grouped folds (± 3.6). In short: "We reproduced the method on different data. Finding which difference matters most would need separate experiments."

**Isn't 77.7 % close to guessing?**
No. Guessing gives 50 % on this balanced dataset, and ROC AUC is 85.2 % (guessing gives 50 %). But it is not good enough to judge a single video on its own, which is why the app shows a probability with caveats, never a verdict.

**How do you know the test is fair?**
Identity grouping (A3): no person appears in both training and test, and the notebook checks this live. The XGBoost settings are the paper's, not tuned on our data.

**Why not use the best feature combination (80.4 %) instead of all 9?**
The best of 511 tries looks good partly by luck (selection bias). The gap of 2.7 points is within the noise (± 3.6 across folds). The paper also uses all 9.

**Why is recall's spread so large (± 12.1)?**
Each fold has only about 30 deepfakes, so a few videos change recall a lot. The pooled confusion matrix (120 of 149 deepfakes found = 80.5 %) is the steadier view.

**Which models does the detector use?**
The InsightFace `buffalo_l` pack handles step ② (face detection and head pose) and step ③ (ArcFace). Its three models are in the glossary; we did not train them. We trained only the XGBoost classifier in step ⑥. ADR-001 records why we chose it: the paper's Dlib is hard to build on Windows and slow on a CPU.

**What is ArcFace, and why use a face-recognition model to detect fakes?**
ArcFace was trained on millions of photos to give the same 512 numbers for the same person and very different numbers for different people. It is very good at noticing identity changes. A face swap mixes two identities, so ArcFace's numbers drift more than in a real video.

**What does a probability of 50 % mean?**
The video sits right where real and deepfake training videos overlap. The app calls it "uncertain". It does not mean half the video is fake.

**Would it work on TikTok or other new deepfakes?**
Not reliably. It has seen only one face-swap method at one compression level. That is the main limitation, stated in the app and the report.

**Do the results depend on the computer?**
Part A is exact on any computer with the locked library versions. Part B can differ slightly between GPU and CPU: the face model's arithmetic differs in the last digits, and a borderline video can move a few points (for example 50 % on a GPU and 43 % on a CPU for the same video).

## 7. Glossary

| Term | Meaning |
|---|---|
| Deepfake (face swap) | A video in which one person's face is replaced by another's, frame by frame. |
| Frame | One still picture of a video. |
| Face embedding | A list of numbers (here 512) that describes a face's identity. |
| ArcFace | The face-recognition model that makes the embeddings. |
| InsightFace `buffalo_l` | The ready-made model pack we use: SCRFD-10G (`det_10g.onnx`) finds faces, a 68-landmark model (`1k3d68.onnx`) gives head pose, and an ArcFace ResNet-50 trained on WebFace600K (`w600k_r50.onnx`) makes the embeddings. Non-commercial research use only. |
| Cosine similarity | How alike two embeddings are: 1 = identical direction, 0 = unrelated. |
| Distribution | The pile of all similarity scores of one video, and its shape. |
| Skewness | Lopsidedness of the pile; negative = longer tail towards low values. |
| Kurtosis | Heaviness of the pile's tails. |
| Percentile (p25, p50, p75) | The value below which 25 %, 50 % or 75 % of scores fall. |
| XGBoost | A classifier made of many small decision trees whose answers are added up. |
| Tree | One small flowchart of yes/no questions about the features. |
| Cross-validation | Testing by splitting the data into folds and testing on each fold in turn. |
| Fold | One of the 5 parts the videos are split into. |
| Identity group | All videos that share any person; kept together in one fold. |
| Data leakage | When test information slips into training and makes results look too good. |
| Confusion matrix | A table of right and wrong predictions per true class. |
| Precision / recall / F1 / ROC AUC | See A4. |
| Gain | How much a feature's splits improve the model; used for feature importance. |
| Kernel | The Python process behind a notebook; "restart kernel" clears its memory. |
| SHA-256 | A file fingerprint; any change to the file changes it. |

## 8. Where to look next

- [How the detector works](how-the-detector-works.md): every step from ① to ⑦ explained in full, with worked examples.
- `README.md`: install guide, app, and the "Study later" list of functions.
- `reports/results/report.md` (produced by training; not in git): every number in Part A with its source files.
- `docs/plans/`: what each part of the project was meant to do, and its test scenarios.
- `docs/engineering/feature-spec.md`: the exact rules for frames, faces and the 9 features.
