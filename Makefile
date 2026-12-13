# Thin alias for machines with make. On Windows use `uv run scope <task>` directly.
# make analyze CLIP=path/to/clip.mp4 Q="The question asked"   make render ID=<clip-id>
.PHONY: doctor types fixtures test lint web analyze render train

doctor:
	uv run scope doctor

types:
	uv run scope types

fixtures:
	uv run scope fixtures

test:
	uv run scope test

lint:
	uv run ruff check pipeline

web:
	npm --prefix web run dev

analyze:
	uv run scope analyze "$(CLIP)" --question "$(Q)"

render:
	uv run scope render $(ID)

train:
	uv run scope train
