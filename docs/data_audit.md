# Data audit (21 December 2026)

Google Drive folder: **Major Project 27**

| File | Size | Dataset | Notes |
|---|---|---|---|
| Train.zip | 8.63 GB | Chákṣu training split | about 230 GB if fully unzipped; streamed instead |
| Test.zip | 2.70 GB | Chákṣu test split | |
| PAPILA.zip | 591 MB | PAPILA | also an extracted copy (folder `PapilaDB-PAPILA-17f8fa…`, README says v1.1) |
| CFPs.rar | 116 MB | GRAPE fundus photos | RAR: needs unrar / 7-Zip |
| json.rar | 14 MB | GRAPE disc/cup outlines | RAR |
| ROI images.rar | 20 MB | GRAPE disc crops | RAR |
| VF and clinical information.xlsx | 445 KB | GRAPE visual fields + clinical data | sheets Baseline (263 eyes) and Follow-up (1,115 visits, 631 with a photo) |

All files the plan needs are present.

Layout facts checked on real samples:
* Chákṣu masks: `3.0_Doctors_Annotations_Binary_OD_OC/Expert k/<Camera>/{Disc,Cup}/<id>`, 8-bit 0/255,
  same size as the photo (e.g. Forus 2048×1536). Remidio photos are `.tif`; mask names add `-1`.
* Chákṣu glaucoma decisions: `6.0_Glaucoma_Decision/…Majority_<Camera>.csv`, one column per expert.
* Chákṣu archives include Mac junk (`__MACOSX`, `.DS_Store`), skipped by the scripts.
* PAPILA contours: `RET###{OD,OS}_{disc,cup}_exp{1,2}.txt`, x y pixel pairs; diagnosis 0 healthy,
  1 glaucoma, 2 suspect.
* GRAPE: 61 field thresholds per visit, −1 = blind spot; the "MD" column under "Progression Status" is a
  0/1 progression flag, so we use mean sensitivity.
