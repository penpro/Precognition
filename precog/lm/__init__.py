import os

# Hub ids by default; a second machine without network access points these at local folders.
MODELS = {"qwen": os.environ.get("PRECOG_LM_QWEN", "Qwen/Qwen2.5-1.5B-Instruct"),
          "smol": os.environ.get("PRECOG_LM_SMOL", "HuggingFaceTB/SmolLM2-1.7B-Instruct")}
