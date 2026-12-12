.DEFAULT_GOAL := help
DATA_DIR ?= data/raw/ddxplus
LOCK     ?= manifests/ddxplus_en.lock.json

.PHONY: help setup lint format typecheck test check data data-lock data-report train eval eval-interactive corpus corpus-lock eval-retrieval eval-llm facilities eval-facilities smoke

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup:  ## Install the project and dev dependencies into .venv
	uv sync

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-format the code
	uv run ruff format .
	uv run ruff check --fix .

typecheck:  ## Static type check (mypy --strict)
	uv run mypy

test:  ## Run the test suite with coverage
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck test  ## Everything CI runs

data:  ## Download DDXPlus (English) and verify it against the committed lock file
	uv run python -m triage.data.download --dest $(DATA_DIR) --lock $(LOCK)

data-lock:  ## First download only: write the lock file (commit it afterwards)
	uv run python -m triage.data.download --dest $(DATA_DIR) --lock $(LOCK) --write-lock

data-report:  ## Integrity check + descriptive statistics -> eval/reports/data/
	uv run python -m triage.data.report --data-dir $(DATA_DIR) --out eval/reports/data/ddxplus_stats.md

train:  ## Train the Phase 2 baselines on real DDXPlus (configs/phase2.yaml)
	uv run python -m triage.pipeline.train --config configs/phase2.yaml

eval:  ## Evaluate on the DDXPlus test split -> eval/reports/phase2/report.md
	uv run python -m triage.evaluation.run --config configs/phase2.yaml

eval-interactive:  ## Phase 3: simulated patients through screening + questionnaire -> eval/reports/phase3/
	uv run python -m triage.evaluation.interactive --config configs/phase2.yaml

corpus:  ## Phase 4: download open-licence sources, verify licences, build chunks; check the lock
	uv run python -m triage.corpus.build

corpus-lock:  ## Rebuild the corpus and rewrite manifests/corpus.lock.json (commit it afterwards)
	uv run python -m triage.corpus.build --write-lock

eval-retrieval:  ## Phase 4: retrieval and grounding-support evaluation -> eval/reports/phase4/
	uv run python -m triage.evaluation.retrieval --config configs/phase4.yaml

eval-llm:  ## Phase 5: LLM explanations, faithfulness, ablation -> eval/reports/phase5/ (needs Ollama)
	uv run python -m triage.evaluation.llm_eval --config configs/phase5.yaml

facilities:  ## Phase 6: build offline facility extracts from Overture Maps places -> data/facilities/
	uv run python -m triage.facilities.overture --config configs/phase6.yaml

eval-facilities:  ## Phase 6: facility finder audit -> eval/reports/phase6/
	uv run python -m triage.evaluation.facility_audit --config configs/phase6.yaml

smoke:  ## End-to-end pipeline check on SYNTHETIC data -> data/smoke/ (not results)
	uv run python -m triage.data.synthetic --out data/smoke/ddxplus --patients 4000
	uv run python -m triage.pipeline.train --config configs/smoke.yaml
	uv run python -m triage.evaluation.run --config configs/smoke.yaml
	uv run python -m triage.evaluation.interactive --config configs/smoke.yaml
