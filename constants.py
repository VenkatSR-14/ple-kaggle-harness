"""Fixed strings and limits for one task run."""

FINISH = "FINISH"
DEFAULT_CLOSING_NOTE = "No file written yet."
DEFAULT_TIMEOUT_SEC = 120

# Kit hard stops. The task message can set a shorter clock.
# session.time_left() is that clock. 21600 seconds is 6 hours.
KIT_TASK_TIMEOUT_SEC = 21600
KIT_EXEC_TIMEOUT_SEC = 600
KIT_MAX_OUTPUT_BYTES = 100_000
KIT_MAX_READ_BYTES = 10_000_000
KIT_MAX_WRITE_BYTES = 10_000_000
KIT_CANCEL_GRACE_SEC = 10
# /tmp and /home/harness in box 1, each. Wiped when the task ends.
KIT_SCRATCH_DISK_BYTES = 1_000_000_000

# Our stops, inside the kit stops.
# Leave time to write the answer before the kit cancels the task.
RESERVE_SEC = 180
# The pad in box 1. A new note that would pass this is refused.
# Notes already stored are kept whole and are never shortened.
SCRATCH_MAX_BYTES = 64_000_000
SCRATCH_PATH = "/tmp/scratch.json"
PRIOR_KEY = "prior"
# Rendered pages and standalone images, next to the pad. Not sent as text.
PAGE_DIR = "/tmp/pages"
# Longest side of a page image sent to the model.
IMAGE_MAX_PX = 4096
# Local AI Studio model. A submitted entry uses the kit's model instead.
LOCAL_MODEL = "gemini-4-neon"
MAX_OUTPUT_TOKENS = 8192
# Used only when the kit did not set a task clock.
LOCAL_MAX_TURNS = 200
# How much of a tool result is pasted into the next prompt.
RESULT_CHARS = 8000
# Every stored note is pasted before the answer. Past this, each note is cut.
DOSSIER_CHARS = 100_000
# A busy call, a dropped call, or an empty reply is tried again.
# 400 and 401 and 403 stop.
MODEL_RETRY_ATTEMPTS = 6
MODEL_RETRY_WAIT_SEC = 5
MODEL_RETRY_WAIT_MAX_SEC = 30
