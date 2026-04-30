# Repair Plan Draft

1. Add source hysteresis around ground single-camera owner changes and air owner takeovers.
2. Reclassify physical bridge primary as a candidate that can be overridden by strong same-frame observations when bridge-to-observation distance is large.
3. Add transition checks for bridge/cam2/interpolation changes that are under the current large-jump threshold but still visible in short windows.
4. Strengthen problem-frame diagnostics so intentional bridge policy frames can still be reported as visually suspect.

This file is diagnosis-only guidance; no production behavior was changed.
