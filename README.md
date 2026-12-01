# ♻️ WasteWise — Automated Waste Detection & Classification

CEMCLRN / MAC-LRN end-of-term project: a **two-tier (Mobile + Cloud) machine learning system**.

* **Tier 1 · Mobile** — a phone web app (no install) that uses the camera and a lightweight
  MobileNetV2 model running **on the phone** (TensorFlow.js) to classify waste as
  *glass, metal, organic, paper, plastic, residual*, and shows the correct bin under RA 9003
  (Compostable / Recyclable / Residual). Works offline and uploads captures when back online.
* **Tier 2 · Cloud** — a FastAPI server that **ingests** images + predictions, **stores** them
  (SQLite + files), shows **trends** on a dashboard, gives a **second opinion** with a bigger
  EfficientNetV2-S model when the phone is unsure, and **retrains + versions** both models.
  New mobile models are pushed to phones automatically.

![architecture](docs/architecture.png)

## Repository layout

```
mobile/                 Tier 1: phone web app (HTML/JS, TensorFlow.js, service worker, IndexedDB queue)
cloud/app/              Tier 2: FastAPI API, SQLite storage, model registry, server inference, dashboard
cloud/training/         prepare_dataset.py, train.py, retrain.py, colab_train.ipynb
cloud/tests/            unit tests
shared/labels.json      classes + bin mapping (single source of truth)
scripts/simulate_phone.py   fake phone uploads (demo data / load test)
docs/                   architecture diagram (Graphviz source + PNG)
report/                 ACM-format LaTeX report (compile on Overleaf)
dataset/                RealWaste goes here (NOT committed, see .gitignore)
data/                   created by the server: database, images, models (NOT committed)
```

---

## 0. One-time setup

**Python:** 3.10 or newer runs the server, the tests and the dataset step.
TensorFlow (training) needs **Python 3.10–3.12**. On Python 3.13, train in Google Colab (step 4).

**Install the server packages** (inside the `cloud` folder):

```bat
cd C:\Users\User\OneDrive\Desktop\waste-classifier\cloud
pip install -r requirements.txt
```

**Get the dataset: RealWaste** (UCI #908, 4,752 images, 9 classes, CC BY 4.0)

1. Download in your browser (≈ 656 MB, wait until it is fully done):
   https://archive.ics.uci.edu/static/public/908/realwaste.zip
2. Extract it into the project's `dataset` folder, so you end up with
   `waste-classifier\dataset\realwaste-main\RealWaste\Plastic\...` etc.
   If Windows' *Extract All* says **"Access denied"**, the download is incomplete or blocked:
   check the size, or right-click the zip → *Properties* → tick **Unblock**, or use
   `tar -xf realwaste.zip -C <folder>` in cmd.

`dataset/` is in `.gitignore`. **Never commit the dataset.**

> **Always run the commands below from the `cloud` folder.** Running them from the project root gives
> `Start directory is not importable: 'tests'` or `No module named 'training'`.

---

## 1. Start the server (Window 1, leave it open)

The server must keep running while you do everything else, so it needs its **own cmd window**:

```bat
cd C:\Users\User\OneDrive\Desktop\waste-classifier\cloud
set ADMIN_TOKEN=mysecret
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Wait for `Uvicorn running on http://0.0.0.0:8000`, then **don't press Ctrl+C and don't type in
this window**. Doing either stops the server. (If `uvicorn` is "not recognized", use
`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`.)

On macOS/Linux use `export ADMIN_TOKEN=mysecret`.

## 2. Test the server (Window 2)

Open a **second** cmd window (Win+R → `cmd`):

```bat
cd C:\Users\User\OneDrive\Desktop\waste-classifier\cloud

:: unit tests -> expect "Ran 7 tests ... OK"
python -m unittest discover -s tests -v

:: build train/val/test splits -> expect "Wrote 4752 images"
python -m training.prepare_dataset --source "realwaste:C:\Users\User\OneDrive\Desktop\waste-classifier\dataset\realwaste-main" --out ..\data\prepared --overwrite

:: send 100 fake phone uploads -> expect "100 ok, 0 failed"
python ..\scripts\simulate_phone.py --server http://localhost:8000 --images ..\data\prepared\test --n 100
```

Expected dataset split (RealWaste's 9 classes mapped to our 6, 70/15/15):

| class | train | val | test |
|---|---|---|---|
| glass | 294 | 63 | 63 |
| metal | 554 | 118 | 118 |
| organic | 593 | 127 | 127 |
| paper | 673 | 144 | 144 |
| plastic | 645 | 138 | 138 |
| residual | 569 | 122 | 122 |

### Check the web pages

| Page | What to check |
|---|---|
| http://localhost:8000/dashboard | KPI cards filled (100 detections, ~85% field accuracy, ~45 ms latency); daily chart, bin doughnut, class chart, recent photos. Run the simulator again with `--n 20`: numbers update within ~10 s without refreshing. |
| http://localhost:8000/label | Type `mysecret` as admin token → click a class under an image → card fades, dashboard "Human-verified labels" +1. With the token cleared you should get **401** (admin actions are protected). |
| http://localhost:8000/docs | Try `GET /api/health`, `GET /api/stats`, `POST /api/detections` with any photo. `predicted_label = banana` must give **422**. |
| http://localhost:8000/app/ | The phone app page loads. It says **"no model"** until step 4 is done. That is expected. |

## 3. Open the app on a phone (Window 3)

Phone cameras only work over **HTTPS**, so expose the laptop with a free Cloudflare tunnel:

```bat
winget install Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8000
```

It prints `https://<random>.trycloudflare.com`. Keep this window open. On the phone, open
`https://<random>.trycloudflare.com/app/`. The link **changes every time** you restart cloudflared.
Without HTTPS you can still use **🖼️ pick a photo**.

## 4. Train the models (Google Colab, free GPU)

"No model" on the phone just means nothing has been trained and uploaded yet.

1. Keep Window 1 (server) and Window 3 (tunnel) running.
2. https://colab.research.google.com → **File → Upload notebook** →
   `cloud\training\colab_train.ipynb`. Then **Runtime → Change runtime type → T4 GPU**.
3. In the first cell set:
   ```python
   REPO_URL = 'https://github.com/<team>/<repo>.git'
   SERVER_URL = 'https://<random>.trycloudflare.com'   # your tunnel link
   ADMIN_TOKEN = 'mysecret'
   USE_FIELD_DATA = False
   ```
   Keep `USE_FIELD_DATA = False` while the server only has **simulated** uploads. They are copies of
   test images, so training on them leaks the test set and inflates accuracy. Set it to `True` once
   you have real phone photos labeled by people.
4. Run the cells **one by one**: use *Option A* (git clone) if the repo is on GitHub, or *Option B*
   (upload `waste-classifier.zip`) if it isn't yet. Skip the other one.
5. The training cell trains both models and uploads them. For a quick first test, change
   `--kinds mobile server` to `--kinds mobile` (≈ 5–10 min).
6. Check: the dashboard **Model registry** shows `mobile v1` (active). On the phone, reload the app or
   tap ⚙️ → **Check for model update**. The top bar changes to **model v1**.
7. Copy the printed metrics (accuracy, macro F1, latency, size) and `confusion_matrix.png` into the report.

**Manual upload instead:** zip the trained folder (the one with `model.json` for mobile, or
`model.keras` for server) and upload it at `/docs` → `POST /api/models/{kind}` with
`X-Admin-Token: mysecret`.

> The dashboard's **Start retraining** button only works on a server that has TensorFlow installed
> (Python ≤ 3.12 + `pip install -r requirements-ml.txt`). Otherwise it returns an error. Use Colab.

## 5. Things to test on the phone (demo rehearsal)

| Test | Expected |
|---|---|
| Live classification | Label, bin colour and top-3 bars update; top-right shows ms/frame |
| Capture | Result card; the photo appears on the dashboard within ~10 s |
| Correction | Tap another class → dashboard "Human-verified labels" goes up |
| Low confidence (< 60%) | Card shows "Cloud model says…" (needs the server model + TensorFlow on the server) |
| Offline | Airplane mode → capture 2 → ⏳ badge = 2 → reconnect → uploaded exactly once |
| Model update | Upload v2 → ⚙️ *Check for model update* → "Updated to model v2" |
| Rollback | Dashboard → *Activate* v1 → phone switches back on next check |
| No camera | 🖼️ pick a photo still classifies |

## 6. Reset before the real demo

The simulated uploads are fake. Before the demo: stop the server (Ctrl+C in Window 1), delete
`data\images` and `data\waste.db*` (keep `data\models` to keep your trained models), then start the
server again. **Don't report simulated numbers as field results.**

---

## Troubleshooting

| Error / symptom | Cause → fix |
|---|---|
| `Start directory is not importable: 'tests'` / `No module named 'training'` | You are in the project root → `cd cloud` first |
| `Dataset folder not found: ...` | Path is wrong or the dataset isn't extracted. Point `--source realwaste:<path>` at the folder that contains `RealWaste\` |
| `No images under ..\data\prepared\test` | Run `prepare_dataset` first |
| `[WinError 10061] ... actively refused it` | The server isn't running → start it in Window 1 and leave that window alone |
| Server prints `Shutting down` | Ctrl+C or typing in Window 1 stopped it → restart it |
| `uvicorn` not recognized | `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000` |
| `No module named fastapi` | `pip install -r requirements.txt` (inside `cloud`) |
| `No module named tensorflow` | Normal on Python 3.13 → train in Colab |
| Phone app says **no model** | Train + upload a model (step 4); check `/api/models/mobile/latest` |
| Camera won't start | Open the `https://…trycloudflare.com/app/` link, not `http://` |
| "Cloud model not available" | Server has no TensorFlow or no server model. Fine for the demo; the phone still works |
| Zip "Access denied" when extracting | Incomplete/blocked download → check size, *Unblock*, or `tar -xf` |
| Slow / locking issues | The project is inside **OneDrive**, which syncs every image. Pause OneDrive or move the project to e.g. `C:\Projects\` |

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_TOKEN` | `change-me` | Model upload/activate, retrain, export, admin labels. **Change it.** |
| `DATA_DIR` | `<repo>/data` | Database, images, model registry |
| `LOW_CONF_THRESHOLD` | `0.6` | Below this phone confidence the cloud model is asked |
| `ALLOWED_ORIGINS` | `*` | CORS (set to your GitHub Pages origin if hosting the app there) |
| `SEED_SOURCES` | – | e.g. `realwaste:C:\...\dataset\realwaste-main` for server-side retraining |

## Deploying to the cloud (optional)

`docker build -f cloud/Dockerfile -t wastewise-cloud .` (from the repo root), then run on any VM /
container platform with a volume mounted at `/data`. Free tiers without persistent disks lose the
database on restart, so for the live demo a laptop + Cloudflare tunnel is the most reliable setup.

## Team workflow

See [CONTRIBUTING.md](CONTRIBUTING.md): every member commits their own part from their own account.

## Credits

RealWaste dataset: S. Single, S. Iranmanesh, R. Raad (2023), UCI Machine Learning Repository, CC BY 4.0.
