# Run log

Newest first. One entry per Kaggle run. Copy the template.

## Template

### run-NNN - YYYY-MM-DD - short title
- Hypothesis: what this run is meant to show
- Change vs previous run: exactly ONE thing (config key, data, code)
- Commit: <git sha>
- Kernel: mugishaalainpaisible/sabyinyo-finetune-v1 (status: COMPLETE / ERROR)
- Data: file, rows, rules hash (python tools/build_rules.py build prints it)
- Result: final loss (finite?), eval numbers vs gates in rules/rules.yaml
- Decision: promote / retry with <next single change> / abandon