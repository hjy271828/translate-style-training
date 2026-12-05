ENDOFTEXT = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
PAD = "<|pad|>"

STYLES = {
    "classical": "<|style:classical|>",
    "english": "<|style:english|>",
    "japanese": "<|style:japanese|>",
}

# 任务 token：复用预留位，已训练好的分词器和模型词表都不用改。
# 没有任务 token 即为对话；改写任务在风格 token 后面加它。
TASKS = {"rewrite": "<|reserved_0|>"}

NUM_RESERVED = 16

SPECIAL_TOKENS = (
    [ENDOFTEXT, IM_START, IM_END, PAD]
    + list(STYLES.values())
    + [f"<|reserved_{i}|>" for i in range(NUM_RESERVED)]
)
