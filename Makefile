PYTHON ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn
PYTEST ?= .venv/bin/pytest

.PHONY: venv install dev test samples demo eval docker-up docker-down clean

venv:
	python3 -m venv .venv

install: venv
	.venv/bin/pip install -r requirements.txt

dev:
	$(UVICORN) app.main:app --reload --host 0.0.0.0 --port 8000

test:
	$(PYTEST) -v

samples:
	$(PYTHON) scripts/generate_sample_pdfs.py

demo:
	$(PYTHON) scripts/demo_e2e.py

eval:
	$(PYTHON) scripts/evaluate.py

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache __pycache__ data/ docs/samples/
