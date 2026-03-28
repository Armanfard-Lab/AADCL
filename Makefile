.PHONY: install run test clean

install:
	pip install -e .

run:
	python -m aadscl --machine Pump --epochs 400

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	rm -rf build/ dist/ *.egg-info/
