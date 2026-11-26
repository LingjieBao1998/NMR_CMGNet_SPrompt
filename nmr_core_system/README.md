# NMR Core Detection System

A Django web application for automated detection of quinolone core scaffolds from
<sup>13</sup>C NMR chemical-shift data. Tasks are queued with Celery, stored in Redis,
and executed on GPU by the CMGNet / CReSS-XGBoost models.

The **default prediction mode is CMGNet-SPrompt**: the CReSS-XGBoost probability is
turned into a scaffold prompt, which conditions CMGNet generation of candidate SMILES.

![Home page — CMGNet-SPrompt is the default mode](docs/screenshots/home.png)

*All screenshots are stored in `docs/screenshots/`. If your Markdown viewer cannot resolve
relative image paths (or you only copied `README.md`), open the self-contained
[`docs/README.html`](docs/README.html) or [`docs/README.pdf`](docs/README.pdf) — the images are
embedded inside those files.*

---

## 1. Features

- **Three prediction modes** (selectable per task):
  | Mode | Value | Description |
  | --- | --- | --- |
  | **CMGNet-SPrompt** (default) | `cmgnet_sprompt` | XGBoost probability → scaffold prompt → CMGNet generates SMILES. Results show each SMILES, an RDKit.js 2D structure with the quinolone core highlighted, and the XGBoost probability. |
  | Ensemble | `ensemble` | XGBoost classification + CMGNet generation + integrated voting decision, with full structural visualisation. |
  | XGBoost Only | `xgboost` | Core-molecule classification only (CReSS-XGBoost). |
- **Asynchronous processing**: Celery worker + Redis broker, real-time progress polling.
- **Single or batch input**: paste chemical shifts, or upload a CSV of up to 5000 entries.
- **Per-user task isolation**: email-based accounts with verification links; each user only sees their own tasks.
- **Bilingual UI**: English / 中文 language switcher.
- **Persistent results**: every prediction is written to `result/<celery_task_id>/result.json`.

---

## 2. Architecture

```
Browser (Django templates + Bootstrap 5)
        │  POST /submission/            GET /queue/  GET /task/<id>/result/
        ▼
Django (manage.py runserver / gunicorn, port 8888)
        │  NMRTask saved, Celery task dispatched
        ▼
Redis (broker, port 6379) ──► Celery worker (GPU)
                                 │
                                 ├── XGBoostPredictor      (CReSS-XGBoost, probability)
                                 └── CMGNetPredictor       (Transformer, SMILES generation)
                                 │
                                 ▼
                    result/<celery_task_id>/result.json
```

- CMGNet checkpoint: `checkpoints/saved_hf_model_0910` + `models/cmgnet/*.ckpt`
- XGBoost model: `models/` (see `core_detection/xgboost_predict.py`)

---

## 3. Deployment

### 3.1 Docker (current production setup)

The service runs in container `nmr-core-system` (image `my-nmr-service:v1.0-web`),
in-container Redis + Celery worker, GPU = host GPU 1 (RTX 4090, `runtime: nvidia`).
The project directory is bind-mounted, so code edits on the host take effect after a restart.

```bash
cd /mnt/data2/NMR_Core_Mol_Detection/nmr_core_system

# Build (only when dependencies change)
docker build -f Dockerfile.web -t my-nmr-service:v1.0-web .

# Start / stop / restart
bash docker_start.sh          # or: docker compose up -d
bash docker_stop.sh           # or: docker compose stop
./manage_docker.sh restart

# Status, logs, shell
./manage_docker.sh status
./manage_docker.sh logs
./manage_docker.sh shell

# Verify GPU inside the container
docker compose exec nmr-core-system python -c "import torch;print(torch.cuda.get_device_name(0))"
```

- Web UI: `http://localhost:8888` (public: `http://118.31.69.203:8888`)
- Admin: `http://localhost:8888/admin`
- Mounts: project → `/app/nmr_core_system`; `../result` → `/app/result`;
  `../models` and `../checkpoints` → read-only.
- After editing Python code or templates you must restart the container so that the
  Celery worker reloads:
  ```bash
  docker compose restart nmr-core-system
  ```
  (Django template changes are picked up immediately; Python module changes are not.)

### 3.2 Native (fallback)

```bash
pip install -r requirements.txt      # Django 4.2, celery 5.3, redis 5.0 ...
python manage.py migrate
python manage.py createsuperuser

./start_redis.sh                     # Redis on :6379
./start_celery.sh                    # Celery worker with CUDA_VISIBLE_DEVICES=0
python manage.py runserver 0.0.0.0:8888
# or: ./start_all.sh  (Redis + Celery + Django together)
```

`start_all.sh` / `stop_all.sh` manage pid files under `logs/`.

---

## 4. Using the Web Interface

All screenshots in this section are taken from the live instance (1600 px wide, fixed
footer hidden). They show the default CMGNet-SPrompt mode.

### 4.1 Home page (`/`)

- Hero section and an overview card for each prediction mode; **CMGNet-SPrompt** is marked *Default*.
- Live counters: total / pending / processing / completed / failed tasks.
- Recent task list.

### 4.2 Submit page (`/submission/`)

![Submit page — CMGNet-SPrompt preselected, advanced options expanded](docs/screenshots/submit.png)

1. **Task name** — free text (required).
2. **Task type** — `single_molecule` or `batch`.
3. **Input** — either paste chemical shifts (comma-separated, e.g. `176.49, 166.02, 153.61`)
   **or** upload a CSV (columns `id, NMR`, max 5000 rows). Exactly one of the two is required.
4. **Advanced options** (collapsible):
   - **Model Selection** — three radio buttons. `CMGNet-SPrompt (default)` is preselected.
   - **XGBoost threshold** — 0.1–0.999 (default `0.5`). Also acts as the SPrompt decision threshold.
   - **Top-K predictions** — 1–30 (default `10`). Used by CMGNet-SPrompt and Ensemble.
5. Submit → redirected to the task queue.

### 4.3 Queue page (`/queue/`)

![Queue page — Mode column shows CMGNet-SPrompt badges](docs/screenshots/queue.png)

- Columns: Task ID, Task name, User, **Mode**, Status, Progress, Positive/Total, Actions.
- The **Mode** column shows a coloured badge: `CMGNet-SPrompt` (teal), `Ensemble` (purple),
  `XGBoost` (orange). Tasks created before the mode field existed default to CMGNet-SPrompt.
- Rows refresh automatically; finished tasks link to the result page.

### 4.4 Result pages

The result layout is chosen by the task's prediction mode.

![CMGNet-SPrompt result page — same layout as the Ensemble result page](docs/screenshots/result-sprompt.png)

**CMGNet-SPrompt result page** (`templates/core_detection/result_sprompt.html`) keeps the
same layout as the original Ensemble result page: one header card with *All Results*,
an **NMR Shift Analysis** summary card on the left, the **NMR Spectrum Visualization**
chart on the right, and a *CMGNet-SPrompt Prediction Results* card below.

| Rank | SMILES Structure | Has Core | XGBoost Probability |
| --- | --- | --- | --- |
| 1 | RDKit.js 2D depiction, quinolone scaffold in pink, SMILES printed underneath | Yes | 0.9871 |
| 2 | … | … | 0.9871 |

- Summary table: task name, task ID, data ID, sample selector (batch tasks only, each
  option shows that sample's XGBoost probability), core / non-core decision, the
  XGBoost probability bar, the SPrompt core badge and the prediction mode.
- The prediction table has the same columns and styling as the Ensemble page
  (`table table-striped table-sm`, DataTables search / paging, dark card headers,
  same buttons). Each SMILES is drawn by RDKit.js in the browser
  (`/static/rdkit/RDKit_minimal.js`) and the SMILES string is printed under the
  structure. The quinolone core scaffold is detected with SMARTS
  (`O=c1c(C(=O)[O,N])c[n]c2ccccc12`, falling back to the ring-only and
  naphthyridone patterns) and highlighted in pink; if a result already carries
  `core_atom_indices`, those are used as a fallback.
- No per-model breakdown (no CMGNet frag / SMILES tabs).
- Processing, failed and pending tasks show the same status alerts as the Ensemble page.

![Single-sample CMGNet-SPrompt result](docs/screenshots/result-sprompt-single.png)

**Ensemble / XGBoost result page** keeps the original rich view: probability bar,
CMGNet frag + SMILES tabs, RDKit.js structure rendering, NMR shift chart, logs.

### 4.5 Contact page (`/contact/`)

Support form; messages are stored as `ContactMessage` records and visible in the admin.

### 4.6 Web routes, JSON APIs

All routes are mounted at the site root (`http://localhost:8888`). Every route requires a
logged-in session except registration / login / email verification / password reset.
`get_user_task_or_404` enforces per-user isolation, so another user's task returns **404**
(not 403).

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Dashboard |
| `/submission/` | GET / POST | Submission form; POST (AJAX) returns JSON |
| `/queue/` | GET | Task queue |
| `/task/<task_id>/` | GET | Task detail and processing logs |
| `/task/<task_id>/result/` | GET | Result page — `result_sprompt.html` for `cmgnet_sprompt`, `result.html` otherwise; `?id=N` selects sample N |
| `/contact/` | GET / POST | Contact form |
| `/register/`, `/login/`, `/logout/` | GET / POST | Email-based accounts |
| `/verify-email/<token>/` | GET | Activates the account (link valid 48 h) |
| `/forgot-password/`, `/reset-password/<token>/` | GET / POST | Password reset |
| `/api/check-email/` | GET | Email availability check used by the register form |
| `/task/<task_id>/delete/` | POST | Delete own task |
| `/task/<task_id>/download/` | GET | Download raw `result.json` |
| `/task/<task_id>/download-batch-results/` | GET | Download the batch result JSON |
| `/task/<task_id>/result/<result_id>/download/` | GET | Download one sample's JSON |
| `/api/task-status/<task_id>/` | GET | Status / progress / `result_data` polling (queue page) |
| `/api/queue-stats/` | GET | Per-user task counters |
| `/api/recent-tasks/?limit=10` | GET | Recent tasks of the current user |
| `/admin/` | GET | Django admin (superuser only): approve users, inspect tasks |

**Submission request** — normal form POST to `/submission/` with the CSRF token:

| Field | Required | Values |
| --- | --- | --- |
| `task_name` | yes | free text |
| `task_type` | no | `single_molecule` (default) / `batch` |
| `input_nmr` | one of the two | comma-separated shifts |
| `input_file` | one of the two | CSV (`id,NMR`), ≤ 5000 rows |
| `model_selection` | no | `cmgnet_sprompt` (default) / `ensemble` / `xgboost` |
| `xgboost_threshold` | no | `0.1`–`0.999`, default `0.5`, clipped server-side |
| `topk` | no | `1`–`30`, default `10` (forced to `1` for `xgboost`) |
| `user_name`, `email` | no | display name / notification address |

**Submission response**:

```json
{"success": true, "task_id": "NMR_20261126040547_98d561df",
 "task_name": "SPrompt E2E test", "total_count": 1,
 "message": "Task submitted successfully"}
```

**Status API response** (`/api/task-status/<task_id>/`) — the queue and result pages poll it:

```json
{"task_id": "NMR_20261126040547_98d561df", "task_name": "...", "status": "completed",
 "progress": 100, "current_step": "Processing completed",
 "submitted_at": "2026-11-26T04:05:47+08:00",
 "processing_start_time": "...", "processing_end_time": "...",
 "processing_duration": 25.9, "celery_status": {"state": "SUCCESS", "info": null},
 "result_data": {"batch_mode": true, "sample_results": ["..."]},
 "error_message": null}
```

`result_data` is only non-null when `status == "completed"`; it has the same schema as
`result.json` (Section 6). `error_message` is only filled for `failed` tasks.

---

## 5. Input Format

**Pasted text** — one sample, comma/space separated <sup>13</sup>C chemical shifts (ppm):

```
176.49, 166.02, 153.61, 148.25, 121.30, 112.05, 107.48
```

**CSV upload** — one row per sample, header required:

```csv
id,NMR
1,"176.49,166.02,153.61,148.25"
2,"175.4,164.8,152.9"
```

Validation: each row must contain numeric shifts; rows failing validation are skipped
and reported. `total_count` in the task reflects the number of valid rows.

---

## 6. Output Format

Results are written to `result/<celery_task_id>/result.json` and stored on the task
(`NMRTask.result_data`). Batch schema:

```jsonc
{
  "batch_mode": true,
  "total_samples": 2,
  "positive_samples": 1,
  "overall_positive_rate": 0.5,
  "sample_results": [
    {
      "sample_id": 1,
      "nmr_shifts": [176.49, 166.02, ...],
      "nmr_count": 7,
      "prediction_mode": "cmgnet_sprompt",
      "xgboost": {
        "probability": 0.9871,
        "is_core_molecule": true,
        "prediction": "core_molecule"
      },
      "cmgnet_sprompt": {
        "predictions": [
          { "rank": 1, "smiles": "O=C(O)c1...", "is_valid": true,
            "has_core_structure": true, "xgboost_probability": 0.9871 }
        ]
      },
      "integrated_decision": {
        "is_core_molecule": true,
        "final_prediction": "core_molecule",
        "confidence": 0.9871,
        "method": "cmgnet_sprompt"
      }
    }
  ],
  "performance_summary": { "...": "model benchmark metadata" }
}
```

- `ensemble` mode adds `cmgnet_frag`, `cmgnet_smiles` and a 3-vote `integrated_decision`
  (`positive_votes`, `total_votes`).
- `xgboost` mode contains only the `xgboost` block plus `integrated_decision`.
- The uploaded CSV is copied to `result/<celery_task_id>/ori.csv` for traceability.

---

## 7. Programmatic Use

```python
from core_detection.ensemble_nmr_predictor import EnsembleNMRPredictor

predictor = EnsembleNMRPredictor()

shifts = [176.49, 166.02, 153.61, 148.25, 121.30, 112.05, 107.48]

result = predictor.predict(
    nmr_list=[shifts],                 # list of samples; one sample here
    celery_task_id="manual_test_001",  # optional: also writes result/<id>/result.json
    xgboost_threshold=0.5,
    num_returns=10,
    prediction_mode="cmgnet_sprompt",  # default in the web app; "ensemble" / "xgboost_only" also valid
)

sample = result["sample_results"][0]
print(sample["xgboost"]["probability"])
for p in sample["cmgnet_sprompt"]["predictions"]:
    print(p["rank"], p["smiles"])
```

Lower-level predictors:

```python
from core_detection.xgboost_predict import XGBoostPredictor
from core_detection.cmgnet_predict import CMGNetPredictor

print(XGBoostPredictor().predict(shifts))                    # {'probability': 0.9871, ...}

cmg = CMGNetPredictor()
print(cmg.predict(shifts, num_returns=10, mode="nmr+frag"))   # scaffold-prompted generation
print(cmg.predict(shifts, num_returns=10, mode="frag"))       # fragment-first decoding
print(cmg.predict(shifts, num_returns=10, mode="smiles"))     # pure SMILES decoding
```

---

## 8. Code Map

| Path | Purpose |
| --- | --- |
| `core_detection/models.py` | `NMRTask`, `TaskLog`, `ContactMessage`, `SystemStatistics` |
| `core_detection/views.py` | Pages + JSON APIs; selects result template by `prediction_mode` |
| `core_detection/tasks.py` | Celery `process_nmr_task`; maps `model_selection` → `prediction_mode` |
| `core_detection/ensemble_nmr_predictor.py` | Mode dispatch, `_sprompt_prediction`, `_ensemble_prediction`, `_xgboost_only_prediction`, `_save_result` |
| `core_detection/xgboost_predict.py` | CReSS-XGBoost classifier |
| `core_detection/cmgnet_predict.py` | CMGNet Transformer (`mode="frag" / "smiles" / "nmr+frag"`) |
| `templates/core_detection/home.html` | Dashboard incl. prediction-mode cards |
| `templates/core_detection/submit.html` | Submission form (CMGNet-SPrompt preselected) |
| `templates/core_detection/queue.html` | Queue with Mode column |
| `templates/core_detection/result.html` | Rich result page (Ensemble / XGBoost) |
| `templates/core_detection/result_sprompt.html` | CMGNet-SPrompt result page, same layout as `result.html` (summary + NMR chart + RDKit.js structure table) |
| `templates/core_detection/base.html` | Layout + EN/中文 translation dictionary |
| `result/<celery_task_id>/` | `result.json`, `ori.csv` |
| `docs/screenshots/` | Screenshots used in this README (1600 px wide, fixed footer hidden) |
| `docs/README.html`, `docs/README.pdf` | Self-contained copies of this manual with the screenshots embedded |

---

## 9. Adding / Changing a Mode

1. `views.py` — add the new value to the `model_selection` whitelist.
2. `tasks.py` — map it in the `prediction_mode` dictionary.
3. `ensemble_nmr_predictor.py` — add an `elif prediction_mode == ...` branch and an
   `_your_prediction(...)` method that fills `sample_result` and sets
   `sample_result["integrated_decision"]`.
4. `submit.html` — add a radio button with the same `value`.
5. `views.py` `task_result` — if the mode needs its own layout, render a dedicated template.

---

## 10. Troubleshooting

| Symptom | Check |
| --- | --- |
| Pages load but tasks stay *Pending* | Celery worker running? `docker compose logs -f` / `logs/celery.log`; Redis up? `redis-cli ping` |
| Task fails with CUDA error | `docker compose exec nmr-core-system python -c "import torch;print(torch.cuda.is_available())"`; host GPU must be the 4090 (GPU 1) |
| `TemplateDoesNotExist: result_sprompt.html` | File not uploaded to the server, or container restarted before upload; verify `templates/core_detection/result_sprompt.html` |
| Mode column shows *CMGNet-SPrompt* for old tasks | Expected: `parameters.model_selection` is absent for legacy tasks, the template falls back to the default |
| Old task opens the rich result page | Its `prediction_mode` is `ensemble`/`xgboost`; only `cmgnet_sprompt` tasks use the minimal page |
| No SMILES in SPrompt results | Check the Celery log for `SPrompt generation failed`; usually the CMGNet checkpoint path or GPU memory |
| `result.json` missing | `../result` volume not mounted; code writes to `/app/result/<celery_task_id>/` |

**Useful commands**

```bash
docker compose logs -f --tail=200 nmr-core-system
tail -f logs/celery.log
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8888/
docker compose exec nmr-core-system python manage.py check
```

---

## 11. Notes

- F1 benchmark of the underlying model: **96.2%** (quinolone scaffold detection).
- `xgboost_threshold` is used both for the classification decision and as the SPrompt
  decision threshold shown on the result page.
- Batch predictions are processed sequentially per sample inside one Celery task; keep
  uploads ≤ 5000 rows to bound runtime.
- The translation dictionary lives in `base.html`; when you add a `data-i18n` key to a
  template, add the English and Chinese strings there too, otherwise the language
  switcher will leave that element untranslated.
