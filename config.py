# ---------------------------------------------------------------------------
# Application-wide constants
# ---------------------------------------------------------------------------

MODEL_NAME = "compound-beta-mini"
TEMPERATURE = 0.1
MAX_TOKENS = 1000
MAX_COMPLETION_TOKENS = 2500

HISTORY_WINDOW = 6          # number of recent messages sent as context
HISTORY_TRUNCATE_LEN = 500  # characters before truncating a history message
LARGE_DF_THRESHOLD = 100    # rows above which summary is used instead of full data
