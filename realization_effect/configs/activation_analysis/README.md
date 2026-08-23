# Activation-analysis configuration

Plans in this directory describe synthetic prompt generation only. They do not
encode an interpretation of the vector. The same machinery can generate any
matched contrast by changing the cell instructions and metadata.

`synthetic_prompt_generation.json` contains training and held-out cells. The
held-out cell is selected with `scripts/generate_heldout_activation_prompts.py`
or with `--split heldout` on the generic prompt-generation CLI.
