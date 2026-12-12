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
# An edit may replace a note with a shorter one.
SCRATCH_MAX_BYTES = 64_000_000
SCRATCH_PATH = "/tmp/scratch.json"
PRIOR_KEY = "prior"
# Rendered pages and standalone images, next to the pad. Not sent as text.
PAGE_DIR = "/tmp/pages"
# Longest side of a page image sent to the model.
IMAGE_MAX_PX = 4096
# Local AI Studio model. A submitted entry uses the kit's model instead.
LOCAL_MODEL = "gemini-4-neon"
# Used only when the kit did not set a task clock.
LOCAL_MAX_TURNS = 200
# How much of a tool result is pasted into the next prompt.
RESULT_CHARS = 8000
# One file is shown on one turn, then dropped. A longer file is cut here.
FILE_CHARS = 50_000
# Mind map carried into the next file. Older keys collapse past this.
MAP_PROMPT_CHARS = 24_000
# One node the model writes. The task's facts, not the source page.
KEY_NOTE_CHARS = 1000
# How many keys one file may add, and how many it may edit.
MAX_MAP_ITEMS = 8
# Every stored note is pasted before the answer. Past this, each note is cut.
DOSSIER_CHARS = 100_000
# Calculation programs in a row before the numbers must be stored.
MAX_CALC_RUN = 3
# Files one task may ask for. More than this is read as a parsing fault.
MAX_ANSWER_FILES = 24
# Looks and programs after the file pass. Then the notes must be enough.
MAX_LOOKS_AFTER_PASS = 40
# Times one file may be opened again after the pass.
MAX_REOPENS = 3
# An answer shorter than this is a title or a stub. It is asked for again.
MIN_ANSWER_CHARS = 400
# A busy call, a dropped call, or an empty reply is tried again.
# 400 and 401 and 403 stop.
MODEL_RETRY_ATTEMPTS = 6
MODEL_CALL_TIMEOUT_SEC = 1500
# The model's reply limit covers its private thinking and its text together.
# Each mode lists thinking settings to try in order. A reply that reaches the
# limit before any text is asked again at the next setting, never the same one.
# A measured call showed the model overruns a token budget twelve times over,
# and keeps to a level, so levels are used. None is the model's own default.
# The solution is worked out on its own turn, so a writing turn thinks little.
_LOW = {"thinkingLevel": "low"}
_LEAST = {"thinkingLevel": "minimal"}
THINK_BUDGETS = {
    "look": (None, _LOW, _LEAST),
    "think": (None, _LOW, _LEAST),
    "write": (_LOW, _LEAST, None),
}
# A file longer than one reply is written in parts and joined.
MAX_ANSWER_PARTS = 12
# Tries for one file before the best reply so far is kept.
MAX_WRITE_TRIES = 3
# After the files are written they are checked against the task and fixed.
MAX_FIX_ROUNDS = 2
MAX_VERIFY_RUNS = 6
VERIFY_FILE_CHARS = 60_000
BUILD_TIMEOUT_SEC = 600
MODEL_RETRY_WAIT_SEC = 5
MODEL_RETRY_WAIT_MAX_SEC = 30
