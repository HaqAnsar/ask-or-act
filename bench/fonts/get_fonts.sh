#!/bin/sh
# Handwriting fonts for the photo orders (SIL Open Font License 1.1, from github.com/google/fonts).
cd "$(dirname "$0")"
for f in caveat/Caveat%5Bwght%5D.ttf patrickhand/PatrickHand-Regular.ttf kalam/Kalam-Regular.ttf reeniebeanie/ReenieBeanie.ttf nothingyoucoulddo/NothingYouCouldDo.ttf; do
  name=$(basename "$f" | sed 's/%5Bwght%5D//')
  curl -sL -o "$name" "https://raw.githubusercontent.com/google/fonts/main/ofl/$f"
done
ls -1 *.ttf
