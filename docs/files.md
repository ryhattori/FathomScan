# Settings and files

| what | where |
|---|---|
| the window's settings | saved on exit and restored at launch (Windows registry, `HKEY_CURRENT_USER\Software\FathomScan`); *File → Save / Load settings* keeps copies as JSON |
| calibration | `Documents\FathomScan\calibration.json`, one entry per objective |
| illumination references | `Documents\FathomScan\flat_reference_<objective>_ch<nm>.npy` |
| dark references | `Documents\FathomScan\dark_reference_bin<n>.npz`, plus `…_gain<dB>.npz` for each non-zero gain |
| the log | `Documents\FathomScan\fathomscan.log` |
| captures | `<output folder>\captures\` |
| brain atlases | `~\.brainglobe\` (or where `BRAINGLOBE_DIR` says), shared with brainglobe-atlasapi |
| an atlas registration | `atlas_registration.json`, beside the scan's stitched images; for a series of slides also `atlas_series.json`, beside the images of the slide it was started from |

Two environment variables point these elsewhere: `FATHOMSCAN_SETTINGS_FILE` (an ini file instead
of the registry) and `FATHOMSCAN_DATA_DIR` (instead of `Documents\FathomScan`). The test suite uses
both, so it can never touch a real instrument's settings.
