REPO_NAME := $(shell basename `git rev-parse --show-toplevel`)


.PHONY:test
test:
	python -m pytest

.PHONY:install-hooks
install-hooks:
	precommit install