# Publishing the repository

The archive is prepared for a fresh Git repository. The public tree contains the transcribed measurements, numerical analyses, figures, tests and research paper. Keep the course workbook, laboratory reports and photographs, and all private application and interview materials in their existing private locations.

Run the commands in the [README](README.md) from the extracted folder, then initialise a local repository and review the staged files.

```sh
git init -b main
git add .
git status --short
git diff --cached --stat
```

After approving the staged contents and destination, commit locally and push to the GitHub remote you select. Check the rendered README, report and numerical verification workflow on GitHub.
