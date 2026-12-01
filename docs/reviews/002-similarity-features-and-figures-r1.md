# Review 002-r1: Pairwise similarity, the 9 features, and report figures

| Field | Value |
|---|---|
| **Plan** | [`002-similarity-features-and-figures`](../plans/002-similarity-features-and-figures.md) |
| **Commits reviewed** | `4a58467..2238348` (branch `claude/plan-002-similarity-features-and-figures`, tip `2238348`; 1 commit) |
| **Date** | 2026-12-01 |
| **Role** | Reviewer (Opus). Independence: this session neither wrote nor planned this code. It was started fresh from the lead session, and the implementer's worktree was not touched. The gates were run in this session's own worktree and venv. |
| **Risk tier** | A: implements the feature contract (feature-spec §§3, 7) and adds dependencies |
| **Verdict** | **Go to QA**. No Critical or High findings. Finding 1 (Medium) should be fixed before QA Q1, because the feature table feeds plan 003. It needs a planner decision on the status name. Findings 2–5 (Low) may be carried. |

## Summary

The implementation matches plan 002 and feature-spec §§2–4 and 7 closely:

- **Similarity.** Strict upper triangle (k = 1) of E·Eᵀ. Computed in float32, cast to float64, with a unit-length check at the §3 tolerance.
- **Features.** The 9 features follow §3 in order, with the stated estimators (`ddof=0`, `skew(bias=True)`, `kurtosis(fisher=True, bias=True)`, linear percentiles).
- **Statuses.** The rules for `not_enough_frames`, `degenerate_distribution` and `missing_cache` are as specified.
- **Feature table.** The §7 table has the exact column order, manifest order, `identities` as target;source, and repr floats. The atomic write gives byte-identical reruns.
- **Figures.** F1–F3 follow AC 6–7: shared bins of 0.01 on [0.4, 1.0], a "< 0.4" note, % of pairs, validated colours, neutral ink, 2 px gaps, a CSV beside every PNG, and no faces or paths.
- **Manifest reader.** Moved to `manifest.py` without a copy. The `extract.py` behaviour is unchanged: the subset check and the `root / path` join are the same.

The main risk is that a nearly constant similarity sample yields NaN features while the row still has status `ok` (finding 1). The plan's Risks section asks the reviewer to rule this out.

## Findings

| # | Severity | File:line | Problem | Rule / requirement | Suggested fix | Status |
|---|---|---|---|---|---|---|
| 1 | Medium | `src/deepfake_detector/features.py:71-89` | The degenerate check only catches samples whose values are all **exactly** equal (or mean 0). `scipy.stats.skew`/`kurtosis` return NaN, with a "Precision loss … catastrophic cancellation" warning, once the variance falls below about (1e-15·mean)², even when the values are not all equal. Such a row gets status `ok` with NaN in `skewness`, `kurtosis` and `kurt_var_ratio`. `write_table` then writes `nan` into an ok row, which plan 003 would train on, and the F2 medians become NaN. **Reproduced:** 1000 × 0.7 with one value moved by one ulp → `ok`, `[0.7, 1.2e-32, nan, nan, 0.7, 0.7, 0.7, 1.8e-32, nan]`. This is very unlikely on real FF++ caches (variance ≈ 1e-3), but nothing guards against it, and the test `test_tiny_variance_ratio_is_kept_as_computed` covers only a variance of 1e-12. | plan 002 Risks ("no silent clipping or NaN"); AC 2; feature-spec §3 (ratios "undefined" → no feature vector); feature-spec §7 (`ok` rows are used for training) | After computing the 9 values, give any non-finite value a non-`ok` status. The natural choice is `degenerate_distribution`, since the moments are numerically undefined. Add a test with the one-ulp sample. **Needs planner decision**: feature-spec §3/§7 name only "variance == 0 or mean == 0" for `degenerate_distribution`, so the planner should confirm whether to reuse that status (and amend §3's wording) or add a new one. | Fixed in the review-fix commit after `3322bef` (`fix(002): review r1 findings 1-5`); non-finite values give `degenerate_distribution` per amended §3 (P1); test with the one-ulp sample |
| 2 | Low | `src/deepfake_detector/figures.py:178` | F1 calls `cache.read` directly, without the `is_fresh` check (spec_version, model_sha256) that `featurize` uses. Suppose the caches are re-extracted with a different model after `featurize` ran. F1 would then show new similarities next to pair selection and F2 values from the old table, with no warning. | feature-spec §4 (a cache is reused only if spec_version and model_sha256 match) | Compare the record's `spec_version`/`model_sha256` with the table row (or call `cache.is_fresh`), and fail with a clear error on a mismatch. | Fixed in the review-fix commit after `3322bef` (`fix(002): review r1 findings 1-5`); F1 compares the cache's spec_version/model_sha256 with the table row and fails with a clear error |
| 3 | Low | `src/deepfake_detector/figures.py:139-150` | `--pairs 006,006` passes validation, and F1 then shows the same pair in both columns. This looks like a valid comparison. | AC 6 (`--pairs` overrides with two pairs); Edge cases ("`--pairs` … clear error") | Reject duplicate pair IDs with a clear error, and add a test. | Fixed in the review-fix commit after `3322bef` (`fix(002): review r1 findings 1-5`); duplicate `--pairs` rejected, with a test |
| 4 | Low | `src/deepfake_detector/featurize.py:234-235` | Only `read_videos` is wrapped. An `OSError` from `write_table` escapes `main` as a raw traceback instead of the usual `error:` line. Examples: an unwritable `--out`, or the CSV open in Excel, which makes `os.replace` raise `PermissionError` on Windows. The temp file is still removed, so no data is left behind. | AC 4 (CLI behaviour); consistency with the error handling in `featurize_video` | Catch `OSError` around `write_table`, print the type only (as on line 108), and return 1. | Fixed in the review-fix commit after `3322bef` (`fix(002): review r1 findings 1-5`); `OSError` from `write_table` prints the type only and returns 1, with a test |
| 5 | Low | `docs/plans/002-similarity-features-and-figures.md:12` | **Implementation commits** says `4a58467..HEAD`, a moving tip. The reviewed range is `4a58467..2238348`. (Plan 001 r1 finding 8 raised the same point.) | workflow rule 5 | Record the fixed SHA range in the next fix commit. | Fixed in the review-fix commit after `3322bef` (`fix(002): review r1 findings 1-5`); plan records the fixed range `a8e29df..3322bef` plus this commit |

## Previous round findings

None (first round).

## Notes for QA

- **Supporting skills.** The user approved `code-review high` and `security-review`.
  - `code-review high` gave 4 items. All were verified against the code and are findings 1–4.
  - `security-review` could not load (it diffs against `origin/HEAD`, and this repo has no remote). Its checks were done by hand. Network: none in the new modules. `np.load(allow_pickle=False)` is still used. Error messages print the exception type for OS/cache errors, not paths. Figures and CSVs hold aggregates and dataset video IDs only. `reports/` is gitignored. The 8 new lock entries all come from `pypi.org` with hashes: matplotlib and its transitive dependencies. scipy is unchanged and now listed as a direct dependency. Both dependencies are named with reasons in the plan and the commit. No security findings.
- **Gates re-run by the reviewer** at `2238348` in this session's own worktree (`uv sync --locked`): `ruff check` pass, `ruff format --check` pass, `mypy src` pass, `pytest` 97 passed, 1 slow deselected. This matches the implementer's claim.
- **Q1/Q2.** After the fix for finding 1, check that no `ok` row in the real `features_v1.csv` holds `nan` or `inf`:

  ```
  grep -c -E ',(nan|inf|-inf),' data/features/features_v1.csv
  ```

  It should print 0.
- **Q3/Q5.** F1 reads the caches directly (finding 2). Run figures only after a fresh featurize on the same caches.
- **Q5.** Do not pass the same pair twice in `--pairs` until finding 3 is fixed.
- **Q12.** F1 uses one y-axis for all four panels (`sharey=True`). If a real video is very concentrated, the fake panels may look flat. The user judges whether this reads well for the report.
