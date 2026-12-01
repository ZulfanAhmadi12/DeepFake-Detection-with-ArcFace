"""All user-facing text of the app, exactly as plan 004 § Copy. Placeholders are filled by
``result.py`` and ``app.py``; no other module writes copy."""

from __future__ import annotations

PAGE_TITLE = "Deepfake check"
INTRO = (
    "Upload a short video of one person talking. The app estimates how likely it is that the "
    "face was swapped, using the method of Norman & Farid (WACV 2026)."
)
PRIVACY = (
    "Your video stays on this computer. It's analysed here and deleted as soon as the analysis "
    "finishes."
)
UPLOADER_LABEL = "Video file (MP4, MOV, AVI or MKV, up to 200 MB)"
BUTTON = "Analyse video"

STEP_READING = "Reading video…"
STEP_FACES = "Finding faces (frame {n} of {m})…"
STEP_COMPARING = "Comparing frames…"
STEP_SCORING = "Scoring…"

HEADLINE = "{p} % estimated chance that this is a deepfake"
LEAN_REAL = "Leans towards real."
LEAN_UNCERTAIN = (
    "Uncertain. The video doesn't clearly match either real or deepfake videos the model "
    "learned from."
)
LEAN_DEEPFAKE = "Leans towards deepfake."
UNDER_LEAN = "This is an estimate, not a verdict. Read the notes below before relying on it."
FRAMES_LINE = (
    "{kept} of {decoded} frames usable ({seconds} s of video). Dropped: {no_face} without a "
    "face, {low_score} unclear face, {pose} head turned too far."
)
CAVEAT_TRAINING = (
    "The model learned from {n_train} FaceForensics++ videos made with one face-swap method and "
    "one compression level. In testing it was right about {cv_accuracy} % of the time. Other "
    "face-swap tools, heavy compression or filters can make the estimate less reliable."
)
CAVEAT_LARGEST_FACE = "Only the largest face in each frame is analysed."
CAVEAT_SHORT = (
    "Short video: {kept} usable frames. The method is more reliable on longer videos; the paper "
    "reports {acc500} % accuracy at 500 frames and {acc4000} % at 4,000."
)
WARNING_DROPPED = (
    "More than half of the frames couldn't be used, so the estimate rests on fewer frames than "
    "usual."
)

EXPLANATION_HEADING = "Why this estimate"
HISTOGRAM_CAPTION = (
    "How similar the face is to itself across every pair of usable frames. Real videos usually "
    "form one tight peak near the top; face swaps often add a lower tail or a second bump."
)
FEATURE_CHART_CAPTION = (
    "This video's 9 measurements (black diamond) compared with the training videos: real "
    "(blue) and deepfake (orange)."
)
DOWNLOAD_BUTTON = "Download results"
DOWNLOAD_HELP = (
    "Saves the estimate, frame counts and the 9 measurements as a JSON file. No video or face "
    "data is included."
)

ERROR_UNREADABLE = (
    "We couldn't read this video. The file may be damaged or in a format we can't open. Try an "
    "MP4 (H.264) file."
)
ERROR_TOO_LONG = (
    "This video is too long to analyse. It has more than 6,000 frames (about 4 minutes at 25 "
    "fps). Trim it to a shorter clip and upload it again."
)
ERROR_TOO_FEW = (
    "Not enough usable frames. We found {kept} frames with a clear, front-facing face; at least "
    "50 are needed. Try a video where one face looks towards the camera."
)
ERROR_DEGENERATE = (
    "We couldn't measure how the face changes, because the frames are almost identical (for "
    "example, a still image saved as a video). Try a real video recording."
)
ERROR_MODEL_MISSING = (
    "The detector model isn't set up yet. Run `uv run python -m deepfake_detector.train`, then "
    "reload this page."
)
ERROR_WEIGHTS_MISSING = (
    "The face model isn't downloaded yet. Run `uv run python -m deepfake_detector.weights "
    "fetch`, then reload this page."
)
ERROR_MODEL_REFUSED = (
    "The saved detector doesn't match this version of the app. Run `uv run python -m "
    "deepfake_detector.train` again, then reload this page."
)
NOTICE_CPU = "No GPU found, so the analysis runs on the processor and will take longer."
REFERENCE_HIDDEN = (
    "Training comparison not shown: the training feature table is missing or doesn't match the "
    "model."
)

# § Copy rows added by the planner for review r1 (P3, P4).
HISTOGRAM_BELOW_NOTE = "{n} frame pairs with a similarity below 0.4 are counted but not drawn."
NOTICE_TEMP_LEFT = (
    "A temporary copy of your video couldn't be deleted. It will be removed the next time the "
    "app starts."
)
ERROR_FACE_MODEL = (
    "The face model couldn't start. Restart the app; if it keeps happening, run `uv run python "
    "-m deepfake_detector.weights verify`."
)
