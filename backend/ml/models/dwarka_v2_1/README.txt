NSIT Dwarka CPCB V2.1 historical model artifacts

Training station: site_115 / NSIT Dwarka, Delhi - CPCB
Training data period: 2024-01-01 through 2025-12-31
Training library: scikit-learn 1.6.1
Forecast horizons used during training: 24h, 48h, 72h

These fitted estimator bundles and their metrics are retained for historical evaluation/model-health reference. They are NOT used by the AERIS Commander live regional modules and are NOT generalized across Delhi-NCR stations. The regional live forecast shown in the portal comes from the separate CAMS Global model feed.

Do not load these pickle files with an unpinned scikit-learn version. backend/requirements.txt pins 1.6.1 for compatibility if the historical experiment is inspected separately.

The held-out 2025 metrics are historical evaluation results, not a live forecast-accuracy guarantee.
