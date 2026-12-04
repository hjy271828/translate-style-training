ENDOFTEXT = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
PAD = "<|pad|>"

STYLES = {
    "classical": "<|style:classical|>",
    "english": "<|style:english|>",
    "japanese": "<|style:japanese|>",
}

NUM_RESERVED = 16

SPECIAL_TOKENS = (
    [ENDOFTEXT, IM_START, IM_END, PAD]
    + list(STYLES.values())
    + [f"<|reserved_{i}|>" for i in range(NUM_RESERVED)]
)
