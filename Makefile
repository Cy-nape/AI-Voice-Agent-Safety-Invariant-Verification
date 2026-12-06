PYTHON ?= python3
PYTHONPATH := src

.PHONY: run test bench serve docker-build docker-run clean

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m voice_audit run --calls 10000 --workers 1

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m voice_audit run --calls 25000 --workers 4

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m voice_audit serve --port 8765

docker-build:
	docker build -t yubi-voice-audit:latest .

docker-run:
	docker run --rm yubi-voice-audit:latest

clean:
	rm -rf artifacts __pycache__ .pytest_cache src/voice_audit/__pycache__ tests/__pycache__
