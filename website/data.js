/*
  ExpertSplit review site: the numbers shown on the Results slide.
  Source: runs/results_summary.md in Drive and docs/PROJECT_CONTEXT.md section 6
  (27 December 2026). Update here if a model is retrained.
*/
window.ES_DATA = {
  target: 0.90,

  // Chákṣu official test set, 336 photos, global calibration (method range_scaled)
  test: {
    D: { name: "Full model D", coverage: 0.905, ci: [0.869, 0.938], width: 0.365, rho: 0.39,
         before: 0.774, dice: [0.965, 0.873], cdrErr: 0.031 },
    A: { name: "Baseline A (Dice only)", coverage: 0.890, ci: [0.854, 0.923], width: 0.350, rho: 0.24,
         before: 0.006, dice: [0.966, 0.874], cdrErr: 0.031 }
  },

  // Leave-one-camera-out, full model D: trained and calibrated on two cameras, tested on the third
  camera: [
    { cam: "Bosch",   n: 125,  coverage: 0.840, width: 0.390, recal: 0.816, recalWidth: 0.35 },
    { cam: "Forus",   n: 106,  coverage: 0.736, width: 0.368, recal: 0.887, recalWidth: 0.68 },
    { cam: "Remidio", n: 1054, coverage: 0.986, width: 0.611, recal: 0.967, recalWidth: 0.49,
      note: "Wide because only 54 calibration photos come from the other two cameras." }
  ],

  // PAPILA, another hospital, two experts, Chákṣu calibration
  papila: {
    D: { coverage: 0.693, width: 0.477, noDisc: 41, n: 488, coverageWithDisc: 0.756 },
    A: { coverage: 0.680, width: 0.453, noDisc: 37, n: 488 }
  },

  claims: [
    { level: "ok",   claim: "A calibrated range covers all five experts on 90% of photos",
      say: "90.5% on the Chákṣu test set (95% CI 86.9 to 93.8), matching the 90% target." },
    { level: "ok",   claim: "The five heads follow where doctors disagree",
      say: "Head spread correlates with expert spread: rho 0.39, against 0.24 for the baseline." },
    { level: "ok",   claim: "Training for the range makes the band meaningful before calibration",
      say: "Before calibration the full model's band already covered 77% of photos; the baseline's under 1%." },
    { level: "no",   claim: "The new losses give narrower intervals",
      say: "Not yet: after calibration both reach about 90% at similar width (0.365 vs 0.350)." },
    { level: "warn", claim: "It holds on a camera it never saw",
      say: "Partly: 84% Bosch, 74% Forus. Recalibrating with 20 patients of the new camera restores it but widens the interval." },
    { level: "no",   claim: "It holds on another hospital (PAPILA)",
      say: "Not yet: 69%, mainly missed discs and CDRs read about 0.1 high. Sprint 2 work." }
  ],

  roadmap: [
    { name: "Sprint 1", when: "Nov 2026 to Jan 2027", review: "Review 1 · TRL 3", done: true,
      items: ["Data preparation for Chákṣu and PAPILA", "Disc locator and five-head model",
              "CDR layer, range-coverage loss, conformal calibration", "Camera test and PAPILA check",
              "Web app demo, 13 automated tests, Review 1 documents"] },
    { name: "Sprint 2", when: "Jan to Mar 2027", review: "Review 2 · TRL 4",
      items: ["Retrain without the broken expert outlines", "Ablation of variants A to E",
              "Uncertainty baselines: MC dropout, deep ensemble", "Camera tests for every model; PAPILA fixes",
              "RecordCheck: flag photo and visual-field mix-ups with GRAPE"] },
    { name: "Sprint 3", when: "Mar to Apr 2027", review: "Review 3 · TRL 5 to 6",
      items: ["RecordCheck panel in the app", "Review queue, batch screening and PDF summary",
              "Offline package", "Paper submission (MIUA 2027 or a MICCAI 2027 workshop), report and viva"] }
  ],

  checklist: [
    "Drop a clean Chákṣu test photo: the locator finds the disc by itself (gold box)",
    "Point out the five heads' outlines on the crop: green disc, blue cup",
    "Read the per-head CDRs, the band and the 90% interval on the chart",
    "Explain the outcome (most photos are borderline: review)",
    "Drop test_Forus_107: a clear eye comes out as no referral",
    "Change the camera: per-camera calibration where it had enough photos",
    "Click on the disc in the photo to place its centre by hand, then \"Find the disc again\"",
    "Show the analysis time (under 1 second) and the notice under the demo"
  ]
};
