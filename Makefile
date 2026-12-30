# Run from the repository root. Override PY on Jetson if its environment differs.
PY ?= .venv/bin/python
HOST ?= 127.0.0.1
PORT ?= 8000
SITE_PORT ?= 8080
MODEL ?=
OUT ?= benchmarks/results/validation.json
PROBE_OUT ?= benchmarks/results/video_probe.json
SOURCE ?= data/sample_video/warp-d-replay.mp4
CLASSES ?= data/Warp-D/classes.txt
FLAGS ?=
VITE_DETECTOR ?= off
MODEL_ARG = $(if $(strip $(MODEL)),--model "$(MODEL)",)

.PHONY: help site-data site-up site-check site-test site-down dashboard upload-dashboard replay export validate video-probe test mlflow

help:
	@echo 'make site-up                       Build and run the website at http://127.0.0.1:8080'
	@echo 'make site-up VITE_DETECTOR=on      Same, with the in-browser detector (see web/README.md)'
	@echo 'make site-check                    Check the running website over HTTP'
	@echo 'make site-test                     Run the TypeScript tests in Docker'
	@echo 'make site-data                     Refresh website numbers from benchmarks/results'
	@echo 'make site-down                     Stop the website'
	@echo 'make dashboard                     Run the configured local video/dashboard'
	@echo 'make upload-dashboard              Wait for private video or image uploads on port 8000'
	@echo 'make replay                        Build the labelled WaRP-D demo video'
	@echo 'make export                        Export the configured checkpoint to ONNX'
	@echo 'make validate MODEL=path           Evaluate a model on the configured test split'
	@echo 'make video-probe MODEL=path         Measure a Jetson video pipeline run'
	@echo 'make test                          Run the repository test suite'
	@echo 'make mlflow                        Open the local MLflow UI on port 5000'
	@echo 'Override PY, HOST, PORT, SITE_PORT, SOURCE, OUT, PROBE_OUT, or FLAGS as needed.'
	@echo 'Jetson example: make upload-dashboard MODEL=exports/02_yolo26m_best_fp16.engine FLAGS="--material-policy --manifest configs/deployments/jetson_fp16_material_v1.json"'

site-up:
	VITE_DETECTOR=$(VITE_DETECTOR) SITE_PORT=$(SITE_PORT) docker compose up --build -d

site-check:
	$(PY) scripts/smoke_site.py --url http://127.0.0.1:$(SITE_PORT)

site-test:
	docker run --rm -v $(CURDIR)/web:/src:ro -w /app node:24-alpine sh -c 'cp -r /src/package*.json /src/src /src/*.ts /src/tsconfig.json . && npm ci --silent && npx vitest run'

site-data:
	$(PY) scripts/build_site_data.py
	$(PY) scripts/build_item_wall.py
	$(PY) scripts/build_sample_photos.py

site-down:
	SITE_PORT=$(SITE_PORT) docker compose down

dashboard:
	$(PY) scripts/run_dashboard.py $(MODEL_ARG) --host $(HOST) --port $(PORT) $(FLAGS)

upload-dashboard:
	$(PY) scripts/run_dashboard.py $(MODEL_ARG) --wait-for-upload --host $(HOST) --port $(PORT) $(FLAGS)

replay:
	$(PY) scripts/make_replay.py

export:
	$(PY) host/export/export_onnx.py

validate:
	@test -n "$(MODEL)" || { echo 'Set MODEL=path/to/model.pt or .onnx'; exit 2; }
	$(PY) scripts/validate_model.py --model "$(MODEL)" --out "$(OUT)" $(FLAGS)

video-probe:
	@test -n "$(MODEL)" || { echo 'Set MODEL=path/to/model.engine'; exit 2; }
	$(PY) scripts/jetson_video_probe.py --model "$(MODEL)" --video "$(SOURCE)" --classes "$(CLASSES)" --out "$(PROBE_OUT)" $(FLAGS)

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PY) -m pytest -q

mlflow:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///.mlflow/tracking.db --host 127.0.0.1 --port 5000
