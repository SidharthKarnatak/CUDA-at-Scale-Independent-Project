#!/bin/bash
set -e
N=${1:-200}
mkdir -p third_party data
B=https://raw.githubusercontent.com/nothings/stb/master
[ -f third_party/stb_image.h ] || curl -sL $B/stb_image.h -o third_party/stb_image.h
[ -f third_party/stb_image_write.h ] || curl -sL $B/stb_image_write.h -o third_party/stb_image_write.h
for i in $(seq 1 $N); do
  [ -s data/img_$i.jpg ] || curl -sL "https://picsum.photos/seed/$i/512/512" -o data/img_$i.jpg
done
echo "Downloaded $N images to data/"
