# TODO: Add Word Report Export Feature for Streamlit App

## Tasks

- [ ] Add `python-docx` package entry to `requirements.txt`.
- [ ] Add import statement for `python-docx` in `app.py`.
- [ ] Create a function `generate_word_report(results, image, filename)` in `app.py` to generate a Word document report containing:
  - Title with timestamp.
  - Predicted disease and confidence score.
  - Table or list of top predicted classes and their probabilities.
  - Embed the input image (uploaded file).
- [ ] Add a new Streamlit download button in the prediction results area in `app.py` to trigger Word report generation and provide the report file for download.
- [ ] Handle errors gracefully and inform the user in UI if report generation fails.
- [ ] Test the new feature to verify:
  - Word reports are generated correctly with all required info.
  - Embedded image is present in the report.
  - Download button works as expected.
- [ ] Commit changes, including modifications to `requirements.txt` and `app.py`.

## Notes
- `python-docx` can be installed via pip.
- The Word report should be clean, nicely formatted, and easy to read.
- File naming for reports should include timestamp.
