#!/bin/bash
# download_training_data.sh
# Downloads one focused tutorial clip per chord from JustinGuitar / similar.
# These videos have clear, close-up, well-lit fretting hand demonstrations —
# ideal for extracting labeled landmark training data.
#
# Usage:
#   chmod +x download_training_data.sh
#   ./download_training_data.sh

mkdir -p training_videos

echo "Downloading chord training videos..."

# G chord — JustinGuitar BC-131 (very clear close-up)
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/G.mp4" \
  "https://www.youtube.com/watch?v=gEzwpqmt2gc"

# C chord — JustinGuitar BC-132
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/C.mp4" \
  "https://www.youtube.com/watch?v=RBYqdBqogo4"

# D chord — JustinGuitar Beginners Stage 1
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/D.mp4" \
  "https://www.youtube.com/watch?v=yh6sPqDEZCY"

# A chord — JustinGuitar BC-112
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/A.mp4" \
  "https://www.youtube.com/watch?v=VkkOFLouQDs"

# Am chord
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/Am.mp4" \
  "https://www.youtube.com/watch?v=1Y2veGF9s44"

# Em chord
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/Em.mp4" \
  "https://www.youtube.com/watch?v=lqcd3jVysXY"

# E chord — JustinGuitar
yt-dlp -f "best[ext=mp4][height<=480]" \
  -o "training_videos/E.mp4" \
  "https://www.youtube.com/watch?v=gGWE3MHBfVQ"

echo ""
echo "Done. Files saved to training_videos/"
ls -lh training_videos/
