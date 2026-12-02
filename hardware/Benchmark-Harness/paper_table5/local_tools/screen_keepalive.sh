#!/bin/zsh
# Keep a phone's screen on (resets the 30-minute OEM screen timeout) with a harmless key press every 4 minutes.
# Usage: screen_keepalive.sh <adb serial>   (stop with: pkill -f 'screen_keepalive.sh <serial>')
S=$1
while true; do
  adb -s $S shell input keyevent 59 >/dev/null 2>&1   # KEYCODE_SHIFT_LEFT: counts as user activity, does nothing visible
  sleep 240
done
