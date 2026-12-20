"""Preview OCR metadata changes without writing to the lecture cache."""

if __name__ == "__main__":
    if __package__:
        from .update_metadata import main
    else:
        from update_metadata import main

    main(preview=True)
