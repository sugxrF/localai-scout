# Contributing

Thanks for helping make local AI hardware guidance more accurate.

- Open an issue before large architectural changes.
- Keep hardware detection read-only and avoid shell execution of user-provided strings.
- Missing hardware data must remain unknown; never infer a GPU model or VRAM capacity.
- Estimators must document assumptions and include tests for scaling behavior.
- Catalog entries require a canonical source URL, artifact identifier, license information, and a verification date.
- Do not submit benchmark results without the exact model artifact, runtime, driver, context, and hardware details.

Run `pytest` and `ruff check .` before opening a pull request.
