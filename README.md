## Repository Notes
In addition to the core modules specified in the PRD, the repository retains:
- `src/utils/generate_diagrams.py` & `src/utils/export_report.py`: Reproducible scripts for generating `docs/architecture_diagram.png`, `docs/er_diagram.png`, and `docs/final_report.pdf`.
- `docs/shap_*.png` & `docs/pdp_top_features.png`: Explainability visualizations referenced in the final technical report.
- `tests/test_pipeline.py`: Extended unit tests covering data cleaning, validation, preprocessing, segmentation, and SHAP explainability.