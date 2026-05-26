# How to push this to GitHub

These commands assume you've downloaded the `transcript_intel/` folder to
your local machine. Do them from inside that folder.

## Option A: Brand-new repository on GitHub

```bash
# 1. Initialize git locally
cd path/to/transcript_intel
git init -b main
git add .
git status                         # sanity-check what's staged
git commit -m "Initial commit: Transcript Intelligence pipeline + README"

# 2. Create the repo on GitHub (via web UI or `gh` CLI)
#    Web UI: https://github.com/new — DO NOT add README/license there;
#            we already have one locally.
#
#    With gh CLI (if installed):
gh repo create transcript-intelligence --public --source=. --remote=origin

# 3. If you used the web UI, add the remote manually:
git remote add origin git@github.com:YOUR_USERNAME/transcript-intelligence.git

# 4. Push
git push -u origin main
```

## Option B: Adding to an existing portfolio repo as a subdirectory

If you have an existing repo like `interview-projects` and want this under it:

```bash
# From your portfolio repo root:
mkdir -p projects/transcript-intelligence
cp -R path/to/transcript_intel/* projects/transcript-intelligence/
cp path/to/transcript_intel/.gitignore projects/transcript-intelligence/  # don't forget dotfiles
cd projects/transcript-intelligence
git add .
git commit -m "Add transcript-intelligence project"
git push
```

## Before you push — final checklist

- [ ] `full_data/` is gitignored (it has customer data — do not push it)
- [ ] `outputs/` is gitignored (regenerable, no need to push)
- [ ] `requirements.txt` is in the root
- [ ] `README.md` looks right when you preview it (GitHub renders Markdown
      natively — try viewing it after the first push)
- [ ] Architecture diagram renders (it's a `.png` so it will)

## After pushing

GitHub will render the README front-and-center on the repo's landing page.
Verify the architecture diagram displays correctly. If it doesn't show up,
the path in the README needs to match the file location (it should already
be correct: `docs/architecture.png`).
