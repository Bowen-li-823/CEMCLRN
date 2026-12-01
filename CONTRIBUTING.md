# Team workflow & commit plan

The spec requires **every member to commit their own work from their own GitHub account**,
with meaningful commit messages, and co-authored commits marked explicitly.
The instructor checks the history, so don't let one person push everything.

## Suggested split (4 members)

| Member | Owns | Main files |
|---|---|---|
| **A** – Mobile UI | camera, capture, result sheet, history, PWA | `mobile/index.html`, `mobile/styles.css`, `mobile/manifest.webmanifest`, `mobile/icon.svg` |
| **B** – Mobile ML & sync | TF.js inference, model caching, offline queue, sync | `mobile/app.js`, `mobile/sw.js`, `mobile/config.js` |
| **C** – Cloud API | FastAPI, database, registry, dashboard, labeling, Docker | `cloud/app/**`, `cloud/Dockerfile`, `cloud/requirements.txt`, `cloud/tests/**` |
| **D** – Training & report | dataset prep, training, Colab, evaluation, diagram, report | `cloud/training/**`, `shared/labels.json`, `docs/**`, `report/**`, `scripts/**` |

Shared: `README.md` and `.gitignore` (whoever creates the repo commits them first).

## Setup

1. One member creates a **public** GitHub repo and adds the others as collaborators.
2. Everyone clones it and sets their identity:
   ```bash
   git config user.name  "Your Name"
   git config user.email "the-email-on-your-github-account"
   ```
3. Work on a branch, push, and open a pull request (or commit to `main` in small steps):
   ```bash
   git checkout -b feature/offline-queue
   git add mobile/app.js
   git commit -m "Add IndexedDB offline upload queue with idempotent retries"
   git push -u origin feature/offline-queue
   ```

## Commit messages

* Imperative, specific: `Add confidence-based cloud second opinion`, not `update` or `fix stuff`.
* Small commits: one feature or fix each.
* **Pair work** — add a trailer line at the end of the message (GitHub then credits both people):
  ```
  Implement model registry rollback endpoint

  Co-authored-by: Member Name <member-email@example.com>
  ```

## Never commit

Datasets, images, `data/`, trained models (`*.keras`, `*.bin`, `saved_model/`), zips, `.env`.
`.gitignore` already excludes these. Put dataset download steps in the README instead.
