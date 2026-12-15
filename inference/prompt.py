"""The prompt contract from docs/PROMPTING.md, in one place.

Training data (data/scripts/build_data_v1.py), eval tasks (eval/tasks/) and
real requests all build their prompts here, so the model sees one shape.
"""

TEMPLATE = "<|user|>\n{prompt}\n<|assistant|>\n{response}"
STOP_STRINGS = ["\n<|user|>", "<|user|>", "\n<|assistant|>", "<|endoftext|>"]

LANGUAGE_LABEL = {"python": "Python 3.12", "typescript": "TypeScript", "bash": "Bash"}

DEFAULT_CONSTRAINTS = {
    "python": "Standard library only. Include every import you use. "
              "Type hints on parameters and return values.",
    "typescript": "Strict TypeScript, no external packages, no exports.",
    "bash": "Pure Bash plus coreutils. Define the function; print the result to stdout.",
}


def build_prompt(language, task, signature="", constraints=None, examples="", context=""):
    """Return the contract body (the {prompt} part of TEMPLATE)."""
    parts = [f"Language: {LANGUAGE_LABEL[language]}", f"Task: {task.strip()}"]
    if context.strip():
        parts.append("Context (already defined, you may use it):\n" + context.strip())
    if signature.strip():
        parts.append(f"Signature: {signature.strip()}")
    parts.append(f"Constraints: {constraints or DEFAULT_CONSTRAINTS[language]}")
    if examples.strip():
        parts.append("Examples/tests:\n" + examples.strip())
    parts.append("Output: code only.")
    return "\n".join(parts)


def render(prompt, response=""):
    """Full model input (response="") or training text."""
    return TEMPLATE.format(prompt=prompt, response=response)


def cut_at_stop(text):
    for s in STOP_STRINGS:
        i = text.find(s)
        if i != -1:
            text = text[:i]
    return text


def fence(language, code):
    tag = {"python": "python", "typescript": "typescript", "bash": "bash"}[language]
    return f"```{tag}\n{code.strip()}\n```"
