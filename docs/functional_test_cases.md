# Functional test cases (Sprint 1)

Automated: `python -m pytest -v tests`. Results below are from the build machine (CPU, synthetic
data with known CDRs) on 21 Dec 2026; rerun on the laptop and record the date. The demo cases
(TC-11 to TC-14) are run by hand in the app with a trained model.

| ID | User story / feature | Steps | Expected result | Actual | Status |
|---|---|---|---|---|---|
| TC-01 | Prepare Chákṣu without unzipping | Run `prep.chaksu` on a zip with 3 cameras × 4 photos × 5 experts | 12 rows, 3 cameras, 5 expert label files each; Mac junk skipped | As expected | Pass |
| TC-02 | Ground-truth CDR is exact | Compare manifest CDRs with the CDRs used to draw the masks | Every error < 0.01 | Max error < 0.01 | Pass |
| TC-03 | Masks stay aligned after crop/resize | Mean brightness inside the cup vs background on the 1280 px photo | Cup at least 40 grey levels brighter | As expected | Pass |
| TC-04 | Output stays small | Total size of prepared files / photos | < 0.4 MB per photo | As expected | Pass |
| TC-05 | PAPILA contours become masks | Run `prep.papila` on 3 patients × 2 eyes | 6 rows, 2 experts each, CDR ≈ 0.5 | As expected | Pass |
| TC-06 | Train → predict → calibrate → app | 2-epoch training, prediction, calibration export, one photo through the app pipeline | Checkpoint, 18 prediction rows with all columns, calibration file, valid outcome and 5 masks | As expected | Pass |
| TC-07 | Unusable photo | Send a black image through the app pipeline | Outcome "unusable" with a message | As expected | Pass |
| TC-08 | 90% coverage | Conformal calibration on 2,000 synthetic calibration eyes, test on 4,000 | Coverage between 88% and 92%; uncalibrated heads below 85% | As expected | Pass |
| TC-09 | Small calibration set | Quantile with 5 scores at 90% | Infinite width (honest "can't guarantee") | As expected | Pass |
| TC-10 | Camera shift repair | Shift test camera; Mondrian with 300 labelled target eyes | Coverage improves and reaches ≥ 87% | As expected | Pass |
| TC-11 | Demo: upload a photo | Start app, upload a Chákṣu test photo | Disc/cup outlines of 5 heads, band, interval, outcome shown | Run on laptop | — |
| TC-12 | Demo: referral rule | Photos with interval fully ≥ 0.6, fully < 0.6, straddling | refer / no referral / borderline: review | Run on laptop | — |
| TC-13 | Demo: manual disc centre | In the website's Live demo, click on the disc in the photo | Crop follows the chosen centre | Run on laptop | — |
| TC-14 | Demo: response time | Upload a photo on the RTX 3050 | Result in under 5 s (time shown under the result) | Run on laptop | — |

The app's start-up and full upload path were also checked on the build machine with an untrained
model (no errors; outcome shown).
