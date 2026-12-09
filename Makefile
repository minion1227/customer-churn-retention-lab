# One command reproduces every number in the reports:  make all
# Windows without make: run the same `uv run churnlab ...` commands shown below.
UV ?= uv
RUN = $(UV) run
CFG ?= configs/config.yaml

.PHONY: setup data snapshots models evaluate score experiment monitor dashboards llm all test lint sample \
        notebooks api compose-up r-check clean

setup:            ## install pinned dependencies (all extras) from uv.lock
	$(UV) sync --all-extras

data:             ## generate the synthetic world (clearly labeled simulated data)
	$(RUN) churnlab generate --config $(CFG)

snapshots:        ## SQL pipeline -> weekly (account, Monday) snapshots
	$(RUN) churnlab snapshots --config $(CFG)

models:           ## tune on validation weeks, score test weeks, fit production model
	$(RUN) churnlab train --config $(CFG)

evaluate:         ## reports/evaluation_report.md
	$(RUN) churnlab evaluate --config $(CFG)

score:            ## this Monday's top-100 list with reason codes
	$(RUN) churnlab score --config $(CFG)

experiment:       ## reports/experiment_report.md (labeled simulation)
	$(RUN) churnlab experiment --config $(CFG)

monitor:
	$(RUN) churnlab monitor --config $(CFG)

dashboards:       ## CSV extracts for Tableau / Power BI
	$(RUN) churnlab export-dashboards --config $(CFG)

llm:              ## ticket-text ablation, call briefs, playbook RAG evaluation (offline unless OPENAI_API_KEY)
	$(RUN) churnlab ticket-text --config $(CFG)
	$(RUN) churnlab briefs --config $(CFG) --limit 20
	$(RUN) churnlab rag-eval --config $(CFG)

notebooks:        ## execute the three notebooks in place
	$(RUN) jupytext --to ipynb notebooks/*.py
	$(RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

all: data snapshots models evaluate score experiment monitor dashboards llm

sample:           ## regenerate the small committed sample used by CI
	$(RUN) churnlab generate --config configs/sample.yaml

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests airflow spark
	$(RUN) ruff format --check src tests airflow spark

api:              ## serve the REST API on :8000
	$(RUN) uvicorn churnlab.api.app:app --reload

demo-data:        ## refresh the hosted demo's data bundle (demo/bundle); commit it to update the live site
	$(RUN) churnlab export-demo

site:             ## build the hosted demo (_site/) and preview it on :8090
	$(RUN) churnlab build-site
	$(RUN) python -m http.server -d _site 8090

compose-up:       ## Postgres + Redis + MongoDB + API + Airflow
	docker compose -f docker/docker-compose.yml up --build

r-check:          ## independent cross-check of the experiment analysis in R
	Rscript R/experiment_crosscheck.R reports/experiment/experiment_outcomes.csv

clean:
	rm -rf artifacts data/processed/* data/raw/synthetic
