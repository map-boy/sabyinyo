# How to prompt the model (the prompt contract)

A small model follows the format it was trained on. The contract below is the format. Every training sample, eval task and real request must use it, so the model sees the same shape in training and in use.

## Contract

    <|user|>
    {system rules, if baked (rules/_compiled/system_prompt.txt)}

    Language: Python 3.12 | TypeScript | Bash
    Task: one or two sentences, concrete.
    Signature: the exact function/class/CLI interface, if known.
    Constraints: libraries allowed, performance, style, error handling.
    Examples/tests: 1-3 input -> output examples or a test snippet.
    Output: code only.
    <|assistant|>

Fixed template: `<|user|>\n{prompt}\n<|assistant|>\n{response}` (configs/finetune_config.yaml). Do not change it between training and inference.

## Rules of thumb

- Be specific about the interface and the tests. Vague tasks produce guesses.
- One task per prompt. Split big features into functions and prompt each.
- Give examples of expected input/output; they are the strongest signal for a small model.
- Ask for code only; the rules file `code-first` already pushes for this.
- Keep prompts in the same style as the training data. Unfamiliar phrasing lowers quality.
- Low temperature for code: 0.1-0.3, top_p 0.95. Raise only to get diverse candidates.

## Get the best output (verification, not hope)

1. Sample n = 5-10 candidates at temperature 0.4-0.8.
2. Run each against the tests/examples in the prompt, and check it against `rules/_compiled/rules_active.json`.
3. Return the first that passes; if none pass, escalate to Opus with the failing outputs and the error messages.

## Governance

Opus may edit this contract, but then every data file and eval task must be regenerated with the new format, and the change is one run-log entry.