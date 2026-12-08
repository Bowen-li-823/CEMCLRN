# ♻️ WasteWise: Automated Waste Detection & Classification

CEMCLRN end-of-term project: a **two-tier (Mobile + Cloud) machine learning system** that tells you
which bin an item goes in, following RA 9003.

* **Tier 1 · Mobile.** This is a phone web app, so there is nothing to install. It uses the camera and a small
  MobileNetV2 model that runs **on the phone** (TensorFlow.js). It sorts waste into six classes:
  *glass, metal, organic, paper, plastic, residual*. Then it shows the bin:
  **Compostable / Recyclable / Residual**. It works offline and uploads captures when the phone is back online.
* **Tier 2 · Cloud.** This is a FastAPI server. It **stores** every capture (SQLite + image files) and shows
  **trends** on a dashboard. When the phone is less than 60% sure, it gives a **second opinion** with a bigger
  EfficientNetV2-S model. It also keeps **versions** of both models, so you can update or roll back.
  New phone models reach the phones automatically.

![architecture](docs/architecture.png)

## Results (model v1, trained on RealWaste)

| | Phone model (MobileNetV2, width 0.5) | Server model (EfficientNetV2-S) |
|---|---|---|
| Test accuracy (712 photos) | **82.0%** | **88.9%** |
| Macro F1 | 0.816 | 0.882 |
| Size | **1.5 MB** | 166 MB |
| Parameters | 0.71 M | 20.3 M |

Confusion matrices and full metrics: `artifacts/mobile/` and `artifacts/server/`.
The hardest classes are **glass** and **plastic** (clear plastic looks like glass).

## Repository layout

```
mobile/                 Tier 1: phone web app (HTML/JS, TensorFlow.js, service worker, offline queue)
cloud/app/              Tier 2: FastAPI API, SQLite storage, model registry, server inference, dashboard
cloud/training/         prepare_dataset.py, train.py, retrain.py, colab_train.ipynb
cloud/tests/            unit tests
shared/labels.json      the 6 classes + bin mapping (used by phone, server and training)
artifacts/mobile/       trained phone model v1 (model.json + .bin) + metrics
artifacts/server/       server model v1 metrics. model.keras is NOT here (166 MB, see step 2)
scripts/                simulate_phone.py: fake phone uploads (for testing the dashboard)
docs/                   architecture diagram
report/                 ACM report draft (LaTeX)
```

Not on GitHub (in `.gitignore`): `data/` (each person's own database, photos and installed models,
created automatically) and `dataset/` (RealWaste, 650 MB, only needed to run the simulator).

---

## 1. One-time setup (first time on a computer)

1. **Python 3.10 or newer** from python.org. During install, tick **"Add Python to PATH"**.
2. **Get the code** (cmd):
   ```bat
   cd Desktop
   git clone https://github.com/Bowen-li-823/CEMCLRN.git waste-classifier
   ```
   (or on GitHub: **Code → Download ZIP** and extract it as `waste-classifier`)
3. **Install the server packages:**
   ```bat
   cd waste-classifier\cloud
   pip install -r requirements.txt
   ```
4. **Install the tunnel tool** (so phones can open the app over HTTPS), then close and reopen cmd:
   ```bat
   winget install Cloudflare.cloudflared
   ```

## 2. Install the trained models (one time)

* **Phone model:** already in the repo (`artifacts/mobile`).
* **Server model:** download `server_model.zip` from the
  [Releases page](https://github.com/Bowen-li-823/CEMCLRN/releases) (or the team's Drive link)
  and extract it into `waste-classifier\artifacts\`. The result should be `artifacts\server\model.keras`.

Then, from the `cloud` folder:

```bat
python -c "from pathlib import Path; from app import settings; from app.db import Database; from app.model_registry import install_model_dir; settings.ensure_dirs(); [print(install_model_dir(Path('../artifacts/'+k), k, Database(settings.DB_PATH), settings.MODELS_DIR)) for k in ('mobile','server')]"
```

It prints one line per model, ending in `'active': True`.
Run it **only once**: running it again adds the same models as v2.

> If you skip the server model, the command adds the phone model and then shows an error for the server model.
> That's fine: the phone app still works, only the server second opinion is missing.

## 3. Run it (every time)

You need **two cmd windows**, and both must stay open.

**Window 1: server**
```bat
cd waste-classifier\cloud
set ADMIN_TOKEN=mysecret
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Wait for `Uvicorn running on http://0.0.0.0:8000`. Don't press Ctrl+C or type in this window,
because that stops the server.

**Window 2: tunnel**
```bat
cloudflared tunnel --url http://localhost:8000
```
It prints a box with your link, e.g. `https://tiger-lamp-sunset-river.trycloudflare.com`.
The words are random and **change every time** you restart it.

**Open it**

| Where | Open | What you see |
|---|---|---|
| Phone | `https://<your-link>.trycloudflare.com/app/` | Allow the camera. The app downloads the model (1.5 MB), then classifies live |
| PC | http://localhost:8000/dashboard | Captures, charts, model versions |
| PC | http://localhost:8000/label | Labeling page (token `mysecret`): click the correct class under each photo |
| PC | http://localhost:8000/app/ | The phone app on the PC (uses the webcam), good for a quick test |

Stop everything with Ctrl+C in both windows.

## 4. Server second opinion (needs TensorFlow on the server)

When the phone is less than 60% sure, the server checks the photo with the big model. This only works if
the server's Python has TensorFlow:

```bat
cd waste-classifier\cloud
pip install tensorflow
```

Check it by starting the server and opening http://localhost:8000/api/health. It should show
`"server_model_available": true`. If pip cannot find TensorFlow for your Python version, install
**Python 3.12** and use it for the server:

```bat
py -3.12 -m venv .venv312
.venv312\Scripts\activate
pip install -r requirements.txt tensorflow
```

Then start the server from that window (step 3, Window 1).

## 5. Retrain the models (Google Colab, free GPU)

1. Open `cloud/training/colab_train.ipynb` in Colab:
   https://colab.research.google.com/github/Bowen-li-823/CEMCLRN/blob/main/cloud/training/colab_train.ipynb
2. **Runtime → Change runtime type → T4 GPU.**
3. First cell: keep `USE_FIELD_DATA = False` to train on RealWaste only. To also use the team's own labeled
   phone photos, set `USE_FIELD_DATA = True` and set `SERVER_URL` to your tunnel link.
   The server must be running.
   **Don't** use the simulated uploads from `simulate_phone.py` for this. They are copies of test photos,
   so training on them makes the results look better than they are.
4. **Runtime → Run all** (about 30 minutes). The notebook already includes the fixes for the
   TensorFlow.js converter.
5. Section 4 prints accuracy, macro F1 and the confusion matrix. The last cell downloads `artifacts.zip`.
6. On the laptop, open `artifacts.zip`. Copy the inner `mobile` folder (inside `mobile_<date>`) and the
   inner `server` folder (inside `server_<date>`) into `artifacts\`, replacing the old ones. Then run the
   install command from step 2. They are added as **v2** and become active.
   The phones pick up the new model the next time they open the app.

Colab doesn't upload the models to the server: the server model is too big for the free tunnel.

## 6. Test checklist (demo rehearsal)

| Test | Expected |
|---|---|
| Live classification | Label, bin colour and top-3 bars update as the camera moves |
| Capture | The photo appears on the dashboard within ~10 s |
| Correction | Tap another class → dashboard "Human-verified labels" goes up |
| Offline | Airplane mode → capture 2 → reconnect → each uploaded exactly once |
| Low confidence (< 60%) | Card shows the server's answer (needs step 4) |
| Model update | Install a new version → phone shows the new model version |
| Rollback | Dashboard → *Activate* the older version → phone switches back |
| No camera | 🖼️ pick a photo still classifies |

Unit tests (from `cloud`): `python -m unittest discover -s tests -v` → expect `Ran 7 tests ... OK`.

**Before the real demo**, clear test captures: stop the server, delete `data\images` and
`data\waste.db*` (keep `data\models`), and start the server again.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'app'` / `'training'` / `'tests'` | Run the command from the `cloud` folder |
| `No module named fastapi` | `pip install -r requirements.txt` inside `cloud` |
| `uvicorn` not recognized | Use `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000` |
| `[WinError 10061] ... actively refused it` | The server isn't running. Start it in Window 1 and leave it open |
| Phone app says **no model** | Do step 2 (install the models), then reload the app |
| Camera won't start | Use the `https://…trycloudflare.com/app/` link, not `http://` |
| Google opens instead of the app | Paste the link in the **address bar**, with your real tunnel words |
| Phone can't open the link | Both windows must be running. Copy the new link if you restarted the tunnel |
| "Cloud model not available" | No TensorFlow or no server model on the server (step 2 / step 4). The phone still works |
| `ValueError: mobile model folder must contain model.json` | The model zip isn't extracted into `artifacts\mobile` |
| Everything is slow | The project is inside **OneDrive**, which syncs every photo. Pause OneDrive or move the project to `C:\Projects\` |

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_TOKEN` | `change-me` | Needed to upload/activate models, export data and label as admin. **Change it.** |
| `DATA_DIR` | `<repo>/data` | Database, photos, installed models |
| `LOW_CONF_THRESHOLD` | `0.6` | Below this phone confidence the server model is asked |
| `ALLOWED_ORIGINS` | `*` | CORS setting |

## Team workflow

See [CONTRIBUTING.md](CONTRIBUTING.md). Every member commits their own part from their own GitHub account.

## Credits

RealWaste dataset: S. Single, S. Iranmanesh, R. Raad (2023), *Information* 14(12):633,
UCI Machine Learning Repository #908, CC BY 4.0.
