PYTHON ?= .venv/bin/python
PLOT_PYTHON ?= /opt/anaconda3/bin/python3
RUN_ENV ?= cloud

.PHONY: all clean-data validate train llm audit leakage eval manifest artifacts test pdf clean

all: validate audit leakage eval manifest artifacts test pdf

clean-data:
	RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.data_cleaning

validate:
	RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.validate_data

train:
	RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.event_study
	RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.retrieval_train
	RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.forecast_models

llm:
	RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.llm_experiments --out results/qwen25_predictions.csv

audit:
	OMP_NUM_THREADS=1 RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.auditable_example

leakage:
	OMP_NUM_THREADS=1 RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.leakage_test

eval:
	OMP_NUM_THREADS=1 RUN_ENV=$(RUN_ENV) $(PYTHON) -m src.evaluate_v1 --out results/evaluation_metrics.json --log data/evaluation_log.txt

manifest:
	RUN_ENV=$(RUN_ENV) $(PYTHON) scripts/build_reproducibility_manifest.py

artifacts:
	$(PLOT_PYTHON) scripts/generate_artifacts.py

test:
	OMP_NUM_THREADS=1 RUN_ENV=$(RUN_ENV) $(PYTHON) -m unittest discover -s tests -v

pdf:
	cd report && tectonic final_report.tex

clean:
	rm -f report/*.aux report/*.bbl report/*.blg report/*.log report/*.out
