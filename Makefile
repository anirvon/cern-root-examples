# Each example directory also builds on its own.
EXAMPLES := histogram-binning vector-of-vectors plotting linear-solvers

.PHONY: all check clean $(EXAMPLES)
all: $(EXAMPLES)

$(EXAMPLES):
	$(MAKE) -C $@

check: all
	python3 -B -m unittest discover -s tests -v

clean:
	@set -e; for dir in $(EXAMPLES); do $(MAKE) -C "$$dir" clean; done
