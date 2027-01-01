# EASS

EASS is a static file scanning service. Its REST API accepts uploads and queues scans for a Celery worker. An ICAP service applies the same analysis pipeline to HTTP traffic. Scan records and reports are stored in PostgreSQL.

This repository is a local technical demo. A `clean` verdict does not guarantee that a file is safe.

## Architecture

| Component | Responsibility |
| --- | --- |
| FastAPI | Uploads, scan status, and report endpoints |
| Redis | Celery task queue and upload rate limiting |
| Celery worker | Hash reputation, MalwareBazaar, YARA, PE analysis, and model checks |
| PostgreSQL | Scan status, layer results, and reports |
| ICAP | Allow or block decisions for REQMOD and RESPMOD traffic |
| EMBER extractor | Extracts 2,381 PE features for the full model |

The REST path is `POST /scans` → a `queued` PostgreSQL record → a Celery task through Redis → `run_scan` in the worker → a stored result → `GET /scans/{scan_id}`. ICAP calls the same `run_scan` function synchronously. When reports are enabled, a separate Celery task builds the report after the scan.

## Run locally

Docker Desktop with Linux containers is required. The first build needs internet access to build images and fetch the EMBER feature extractor and YARA Forge rules. Model files are included under `models/`.

From PowerShell:

```powershell
git clone https://github.com/elifabanoz/eass.git
cd eass
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Add your MalwareBazaar Auth-Key to .env if you have one. Never commit it.
docker compose up -d --build
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
```

If you already have the repository, run the commands from its root and skip `git clone`. API documentation is at <http://127.0.0.1:8000/docs>. API and ICAP bind to `127.0.0.1` by default. It is normal for the `migrate` service to finish with `Exited (0)`.

Without `MALWAREBAZAAR_AUTH_KEY`, online hash lookup and dump refresh are unavailable; the local EICAR hash check and other scanning layers still work. `REPORTS_ENABLED=true` enables report endpoints. External threat intelligence also requires `OFFLINE_MODE=false` and an Auth-Key. Optional language-model report sections require a compatible `LLM_BASE_URL` and `LLM_MODEL`; those sections may be unavailable without a model service.

## Demo

1. Upload `C:\Windows\System32\notepad.exe` with `POST /scans` in Swagger.
2. Use the returned `scan_id` with `GET /scans/{scan_id}` and, when reports are enabled, `GET /scans/{scan_id}/report`.
3. In another terminal, run `docker compose logs -f --tail=20 worker` to show Celery receiving and completing the task.
4. Run `python scripts/smoke_live.py` to test the EICAR signature through REST, inside a ZIP file, and through ICAP. The script checks for `malicious` verdicts and an ICAP block response. EICAR is a test file, not malware.

## YARA rules

Two rule sets are used:

- `rules/eass.yar` is kept in this repository. It covers EICAR, process injection API names, PowerShell and WScript downloaders, encoded PowerShell commands, PDF files that launch a program when opened, automatic VBA macros, and Office files with a remote template.
- `rules/forge.yar` is built from the [YARA Forge](https://github.com/YARAHQ/yara-forge) core package. `docker compose up --build` creates it inside the image. It is not committed.

`python -m eass.update_yara` downloads a pinned release, checks its SHA-256, and keeps only rule sets under the Detection Rule License, BSD, Apache 2.0, or MIT licenses. Release `20261227` gives 2,897 of 5,091 rules. Rule sets without a license or under the GPL are removed. To move to a newer release, change `RELEASE` and `RELEASE_SHA256` in `eass/update_yara.py`.

Each match in the scan result keeps the rule author, source, and license. A rule with `high` confidence, or a YARA Forge score of 80 or more, gives a risk score of 100. Other matches give 40, which is `suspicious`. If `rules/forge.yar` is missing, only the local rules run; the `rulesets` field in the result shows which sets were used.

The `coverage` field is `partial` when a file type is not fully supported or a layer failed. A partial scan is never called `clean`, but an indicator that was found is still reported.

## Archives and Office files

Every file inside a ZIP file is written to the quarantine volume under a random name, goes through the same layers, and is then deleted. This includes DOCX, XLSX, and PPTX files, which are ZIP archives. The archive gets the highest risk score found inside it, and the result lists up to 20 flagged files.

| Limit for one scan | Value |
| --- | ---: |
| Nested archive levels | 3 |
| Files | 1,000 |
| Size of one file | 20 MB |
| Total unpacked size | 100 MB |
| Time | 15 seconds |

The archive is `partial`, not `clean`, when a limit is reached, a file is password-protected or unreadable, or data comes before the archive. Files inside an archive are checked against the local hash list only, not MalwareBazaar online.

VBA source is extracted from legacy Office files and from `vbaProject.bin`, then checked with the YARA rules. The presence of a macro alone does not change the verdict.

## Model training and results

The full PE model used at runtime averages the outputs of two LightGBM models trained on features from [EMBER 2018 v2](https://github.com/elastic/ember) and [BODMAS](https://whyisyoung.github.io/BODMAS/). The EMBER selection contained 100,000 benign and 100,000 malicious records: 160,000 for fitting and 40,000 for validation. Another 20,049 BODMAS records from August–October 2019 were used for fitting, and 16,371 from November–December 2019 for validation. The models were trained on extracted features, not raw EXE files.

Both models used 700 trees, 127 leaves, and a 0.05 learning rate. The second model excluded two features. Runtime predictions are averaged and compared with the `0.7376758677690286` threshold recorded in `models/ember_full_lgbm.json`. The threshold was selected against limits of 1% false positives on EMBER validation and 0.5% on late-2019 BODMAS validation. Model probability is distinct from EASS's 0–100 risk score and final verdict.

| Evaluation | Samples | Recall | False positive rate |
| --- | ---: | ---: | ---: |
| EMBER validation | 40,000 | 95.725% | 1.000% |
| BODMAS 2020 | 87,284 | 99.279% | 0.177% |

These figures come from `models/ember_full_lgbm.json`. The official EMBER test set and BODMAS 2020 data were viewed during earlier experiments, so these are exploratory results rather than a fully blind final test. They do not guarantee performance on current real-world files. Training and evaluation scripts are in `experiments/`; the training datasets are not included in this repository.

## Detection evaluation

`experiments/collect_samples.py` and `experiments/eval_detection.py` measure detection on recent malware. No results are published yet. The comparison covers local YARA rules, all YARA rules, the ML model alone, the full pipeline, and optionally ClamAV. Hash lookups are disabled because the samples come from the same source as the hash list.

Use an isolated Linux virtual machine without shared folders or a shared clipboard. Samples are never run. They stay in encrypted ZIP files and are unpacked one at a time during the scan. The evaluation refuses to read malicious samples while the machine has a network route.

```bash
python -m pip install ".[ml,eval]" && python -m eass.update_yara
docker run -d --read-only --tmpfs /tmp -p 127.0.0.1:8090:8090 eass-ember:local
export EMBER_EXTRACTOR_URL=http://127.0.0.1:8090/features
python -m experiments.collect_samples --output samples
# Disconnect the network before the next command.
python -m experiments.eval_detection --malicious samples --benign benign --output results
```

`collect_samples` needs `MALWAREBAZAAR_AUTH_KEY` and takes a quarter of each target per run, so weekly runs spread the collection over a month. Results are written as `results.csv`, `summary.json`, and `summary.md` with 95% confidence intervals.

### Samples from earlier months

`experiments/collect_history.py` collects the same number of PE samples for each month, so detection can be compared over time. Sign in at the [MalwareBazaar export page](https://bazaar.abuse.ch/export/) and download the full CSV dump first.

```bash
python -m experiments.collect_history --catalog full.csv.zip --output history --dry-run
python -m experiments.collect_history --catalog full.csv.zip --output history
```

The default is 300 samples for each month from January 2024 to December 2026, 10,800 in total. One run makes at most 1,900 requests because MalwareBazaar allows 2,000 downloads per day. Run the same command again on the next day to continue. Months take turns, a named family is limited to 10% of a month, and the selection is fixed by the catalog and `--seed`. Keep the same catalog file until the collection is complete.

### How rules age

`experiments/rule_aging.py` scans every sample with 36 YARA Forge core releases, the last one of each month from January 2024 to December 2026. Their SHA-256 values are recorded in `experiments/forge_releases.json`. The lag is the sample month minus the release month, so a lag of 1 or more means that the rules were published before the sample was first seen.

```bash
python -m experiments.rule_aging fetch --releases releases
# Disconnect the network before the next command.
python -m experiments.rule_aging scan --releases releases --malicious history --benign benign --output aging
python -m experiments.rule_aging report --output aging --ml results/results.csv
```

The full core package is used here, including rule sets that `eass.update_yara` leaves out because of their license. The report gives the detection rate for each lag, the change from lag 1 on the same samples, and the gain from scanning older samples with the newest rules. Rules written by analysts and rules generated by YARA-Signator are counted separately. Intervals resample malware families, because samples of one family are not independent. `--ml` adds the overlap with the ML model.

The scan needs about 2 GB of memory and can be stopped and continued.

## Limitations

- RAR, 7z, and ZIP64 archives and password-protected files are not unpacked. Excel 4.0 macros and DDE fields are not analyzed.
- Analysis of files other than PE, text, and ZIP is limited.
- YARA rules cover known patterns only, and detection rates were not measured on live malware. No hash match does not establish that a file is safe.
- With the default `ICAP_FAIL_MODE=closed`, ICAP blocks file types without full support, including PDF and Office files with macros. A ZIP file follows its contents. PNG, JPEG, GIF, and WebP images are allowed if no layer failed, nothing matched, and the file structure is valid with no data after the image. Set `ICAP_ALLOW_IMAGES=false` to block them too. The recorded verdict stays empty, not `clean`. This check finds appended or broken data. It does not find exploits against image decoders.
- Report recommendations do not automatically quarantine or release files.
- This Compose setup is for a local demo. `compose.vps.yaml` is deployment preparation; a VPS deployment has not been verified.

## Checks

```powershell
python -m pip install '.[dev,train]'
ruff check .
ruff format --check .
python -m pytest -q
python -c "import eass.api, eass.worker, eass.icap.server"
```

The latest local run passed all 149 tests and Ruff checks. GitHub Actions runs the same commands, then builds the Docker images and runs the live smoke test; check the workflow result for the current commit.
