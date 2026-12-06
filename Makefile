IMAGE ?= yubi-bond-engine

.PHONY: run serve test local
run:            ## one command: build image, run tests + demo/benchmark (<3 min)
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

serve:          ## API + UI on http://localhost:8000
	docker build -t $(IMAGE) .
	docker run --rm -p 8000:8000 $(IMAGE) uvicorn src.api:app --host 0.0.0.0 --port 8000

local:          ## no Docker: venv + tests + demo
	python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
	.venv/bin/python -m pytest -q && .venv/bin/python -m src.demo
