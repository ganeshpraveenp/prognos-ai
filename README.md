# PROGNOS AI: Project Structure

```
prognos-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example                    # LLM_API_KEY=... (real .env is git-ignored)
├── run_backend.sh / run_app.sh     # start commands
│
├── configs/
│   ├── diabetes.yaml               # lr, epochs, folds, seed, paths
│   ├── chd.yaml                    # HHO population, iterations, search space
│   ├── pneumonia.yaml              # image size, batch size, backbone
│   ├── fusion.yaml                 # tau_q threshold, alert rules
│   └── app.yaml                    # model paths, LLM name, temperature
│
├── data/                           # git-ignored
│   ├── raw/                        # diabetes csv, heart csv, chest_xray/
│   ├── processed/                  # cleaned arrays, resized images
│   └── splits/                     # fold indices, patient-level image splits
│
├── src/
│   ├── common/
│   │   ├── io.py                   # load/save csv, models, json
│   │   ├── schema.py               # PatientInput, BranchOutput, FinalReport
│   │   ├── metrics.py              # recall, specificity, precision, F1, AUC
│   │   ├── seed.py                 # fix random seeds
│   │   └── config.py               # read yaml configs
│   │
│   ├── ingestion/                  # MODULE 1
│   │   ├── validators.py           # range checks, quality flags
│   │   ├── units.py                # mmol/L <-> mg/dL, HbA1c % <-> mmol/mol
│   │   ├── form_parser.py          # form values -> feature dict per branch
│   │   ├── report_parser.py        # (optional) pdfplumber + regex for lab reports
│   │   ├── preprocess_tabular.py   # clean, encode, scale (fit on train only)
│   │   ├── preprocess_xray.py      # resize 224x224, normalize, augment
│   │   └── balancing.py            # ProWSyn inside training folds
│   │
│   ├── branches/                   # MODULE 2
│   │   ├── base.py                 # Branch interface: predict(), explain()
│   │   ├── diabetes/
│   │   │   ├── data.py             # load DPD, dedupe, folds
│   │   │   ├── models.py           # HighwayLayer, LeNet1D, TCN, HiLe, HiTCLe
│   │   │   ├── baselines.py        # LR, RF, XGBoost baselines
│   │   │   ├── train.py
│   │   │   ├── evaluate.py         # 10-fold CV, metrics
│   │   │   └── branch.py           # DiabetesBranch(Branch) used by the app
│   │   ├── chd/
│   │   │   ├── data.py             # UCI, core vs full feature sets
│   │   │   ├── hho.py              # standard Harris Hawks Optimization
│   │   │   ├── hhho.py             # hybrid version (3 paper enhancements)
│   │   │   ├── tune.py             # nested CV tuning of SVM/LR/KNN/RF
│   │   │   ├── train.py
│   │   │   ├── evaluate.py
│   │   │   └── branch.py           # CHDBranch(Branch)
│   │   └── pneumonia/
│   │       ├── dataset.py          # PyTorch Dataset, patient-level split
│   │       ├── davit.py            # ViT + shallow CNN, domain adaptation
│   │       ├── train.py
│   │       ├── evaluate.py         # multi-seed fixed split
│   │       └── branch.py           # PneumoniaBranch(Branch)
│   │
│   ├── xai/                        # MODULE 3
│   │   ├── schema.py               # {disease, factors[], overlay_path}
│   │   ├── shap_tabular.py         # TreeExplainer / Kernel / Deep
│   │   ├── lime_tabular.py         # local cross-check (diabetes)
│   │   ├── integrated_gradients.py # Captum, differentiable models only
│   │   ├── gradcam.py              # CNN Grad-CAM + ViT attention maps
│   │   └── consistency.py          # SHAP rank stability, Grad-CAM fidelity
│   │
│   ├── fusion/                     # MODULE 4a
│   │   ├── completeness.py         # q_d (Eq 3.1), mask m_d (Eq 3.2)
│   │   ├── meta_learner.py         # p_d (Eq 3.3), fit with random masking
│   │   ├── confidence.py           # c_d with binary entropy (Eq 3.4)
│   │   ├── alerts.py               # cross-disease rules, family-history context
│   │   └── fuse.py                 # assemble full risk profile
│   │
│   ├── report/                     # MODULE 4b
│   │   ├── prompt.py               # system + user prompt, safety rules
│   │   ├── deidentify.py           # strip names/IDs before any API call
│   │   ├── llm_client.py           # API call, low temperature, timeout
│   │   ├── number_check.py         # every number in text must match input
│   │   ├── template_fallback.py    # deterministic explanation
│   │   └── report_builder.py       # compile final structured report
│   │
│   ├── pipeline.py                 # patient input -> final report (end to end)
│   │
│   └── app/
│       ├── api.py                  # FastAPI: POST /predict, GET /health
│       ├── dashboard.py            # Streamlit entry page
│       ├── components/
│       │   ├── input_form.py       # form + X-ray uploader
│       │   ├── confirm_values.py   # confirmation table
│       │   ├── risk_cards.py       # 3 disease cards + confidence
│       │   ├── explain_view.py     # SHAP bars, X-ray heat-map
│       │   └── warnings.py         # data-quality, domain-shift, disclaimer
│       └── static/                 # logo, css
│
├── notebooks/                      # EDA and quick experiments only
│   ├── 01_diabetes_eda.ipynb
│   ├── 02_diabetes_baseline_shap.ipynb
│   ├── 03_chd_eda.ipynb
│   └── 04_xray_eda.ipynb
│
├── tests/
│   ├── test_no_leakage.py          # train/test never overlap
│   ├── test_validators.py
│   ├── test_units.py
│   ├── test_fusion.py              # masking and confidence behaviour
│   ├── test_number_check.py
│   ├── test_branch_interface.py
│   └── test_pipeline_e2e.py        # sample patient, full run
│
├── results/                        # mostly git-ignored
│   ├── models/                     # .pt, .pkl (ignored)
│   ├── metrics/                    # json per branch (committed)
│   └── figures/                    # confusion matrices, SHAP plots, Grad-CAM
│
├── sample_data/                    # one demo patient (JSON) + 1 sample X-ray
└── docs/                           # diagrams, report, slides
```
