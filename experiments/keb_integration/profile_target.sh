#!/bin/sh
# what ncu starts for each config (in place of "python -m scripts.profile --target ...")
exec "$OURS_PY" "$OURS_HERE/profile_target.py" "$@"
