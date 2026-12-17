# Optional shortcuts; Python commands in README work without make.
.PHONY: smoke data pilot search test analyze
smoke:
	promptopt smoke
data:
	promptopt prepare
pilot:
	promptopt pilot
search:
	promptopt search
test:
	promptopt test
analyze:
	promptopt analyze --out results
