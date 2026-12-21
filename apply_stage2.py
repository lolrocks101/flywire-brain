"""Compatibility notice for the former Stage 2 file-generation script.

Stage 2 source files are now committed directly. The old script contained a
large quoted source blob and was syntactically invalid, so it is intentionally
non-destructive and only reports the supported workflow.
"""


def main() -> None:
    print("Stage 2 files are already present; no generation step is required.")


if __name__ == "__main__":
    main()
