#!/usr/bin/env bash
# Publish this repository using the authenticated GitHub CLI account.
set -euo pipefail

REPOSITORY="eigenfaces-pca-recognition"
EXPECTED_OWNER="juaniflls"
DESCRIPTION="Reproducible Eigenfaces/PCA research: facial image matrices, SVM and KNN model selection, and audited results."
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

DRY_RUN=false
AUTO_YES=false
for option in "$@"; do
  case "$option" in
    --dry-run) DRY_RUN=true ;;
    --yes) AUTO_YES=true ;;
    *) echo "Unknown argument: $option. Use --dry-run or --yes." >&2; exit 2 ;;
  esac
done

[[ -f README.md && -f eigenfaces_pca_study.ipynb && -f .gitignore ]] || {
  echo "Run this script from the extracted repository folder, with all project files present." >&2
  exit 1
}

if "$DRY_RUN"; then
  echo "DRY RUN — no files, repositories or Git history will be modified."
  echo "Expected repository: https://github.com/${EXPECTED_OWNER}/${REPOSITORY}"
  echo "Working directory: $PROJECT_DIR"
  echo "Files included (excluding generated images and cache):"
  find README.md eigenfaces_pca_study.ipynb requirements.txt figures results docs scripts -type f | sort
  echo "A normal run requires: git, GitHub CLI (gh), and gh auth login."
  exit 0
fi

for bin in git gh; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Missing command: $bin" >&2
    if [[ "$bin" == "gh" ]]; then
      echo "On macOS: brew install gh && gh auth login" >&2
    fi
    exit 1
  fi
done

if ! gh auth status >/dev/null 2>&1; then
  echo "GitHub CLI is not authenticated. Run: gh auth login" >&2
  exit 1
fi

OWNER="$(gh api user --jq '.login')"
if [[ "$OWNER" != "$EXPECTED_OWNER" ]]; then
  echo "Authenticated GitHub login is '$OWNER', expected '$EXPECTED_OWNER'." >&2
  echo "Switch accounts with gh auth switch, or edit EXPECTED_OWNER intentionally." >&2
  exit 1
fi

if [[ -d .git ]]; then
  CURRENT_ORIGIN="$(git remote get-url origin 2>/dev/null || true)"
  if [[ -n "$CURRENT_ORIGIN" ]] && [[ "$CURRENT_ORIGIN" != "https://github.com/$OWNER/$REPOSITORY.git" ]] && [[ "$CURRENT_ORIGIN" != "git@github.com:$OWNER/$REPOSITORY.git" ]]; then
    echo "An unrelated Git remote already exists: $CURRENT_ORIGIN; stopping for safety." >&2
    exit 1
  fi
else
  git init
  git branch -M main
fi

if [[ -z "$(git config user.name || true)" ]]; then
  git config user.name "$OWNER"
fi
if [[ -z "$(git config user.email || true)" ]]; then
  USER_ID="$(gh api user --jq '.id')"
  git config user.email "${USER_ID}+${OWNER}@users.noreply.github.com"
fi

git add README.md eigenfaces_pca_study.ipynb requirements.txt .gitignore .gitattributes publish_to_github.sh scripts docs results figures

echo "Files staged for GitHub:"
git diff --cached --stat
if ! "$AUTO_YES"; then
  read -r -p "Publish these files to a GitHub repository for $OWNER? [y/N] " RESPONSE
  case "$RESPONSE" in y|Y|yes|YES) ;; *) echo "Cancelled, no remote publication."; exit 0 ;; esac
fi

if ! git diff --cached --quiet; then
  git commit -m "Publish reproducible Eigenfaces and PCA research"
fi

if gh repo view "$OWNER/$REPOSITORY" >/dev/null 2>&1; then
  echo "Repository already exists. Pushing only to its existing main branch."
  if ! git remote get-url origin >/dev/null 2>&1; then
    git remote add origin "https://github.com/$OWNER/$REPOSITORY.git"
  fi
  git push -u origin main
else
  gh repo create "$OWNER/$REPOSITORY" --public --source=. --remote=origin --push --description "$DESCRIPTION"
fi

printf '\nPublished successfully: https://github.com/%s/%s\n' "$OWNER" "$REPOSITORY"
