.PHONY: download-data preprocess train evaluate all

download-data:
	python src/download.py

preprocess: download-data
	python src/preprocess.py

train: preprocess
	python src/train.py

evaluate: train
	@echo "Pipeline finished successfully!"

all: evaluate