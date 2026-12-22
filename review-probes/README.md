# Preset verification

Loader head 0e0017f102c1881285eba4cf16ac79e9f1c11cb8. Run from the repository root.

- `node review-probes/orders.mjs` checks 432 combinations of three independent removals, three restorations, enclosing spans and external separators. Zero mismatches.
- `python review-probes/compare.py /path/to/SLRD` uses SLRD #30 at c0dbffbcf3f65c7086abfd6133fbd9db0ddbed64. All 216 decisions agreed across 27 literal cases, two case settings, two word settings and both occurrence modes. The comparison checks whether a selector resolves. It does not compare token rows, expansion records or model outputs.
- The backend snapshot experiment wrote a vacant document with a separate active target through #98, #97 at 68d944abe7c15254cd329d76ed2cc6f87362d00c and #98 again. Reopening the store after each write preserved the document. Selection and policy JSON matched. This experiment used unchanged text and no counterfactual filters.
- The browser suite ran under Chromium 158.0.8127.0 with the repository API fixture. It exercises a remote library event and a delayed write. It does not start a second server process or a model.
