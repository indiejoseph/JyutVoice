"""Fill the @KEY@ fields of a config template: `python render_config.py template.yaml out.yaml KEY=value ...` (a value may contain `\\n` for several lines).

Why not hyperpyyaml's own `!ref`: paths and lists of datasets differ per job, and the template is checked into the repository without any machine's paths in it.
Fails when a field of the template has no value, or a value is given that the template does not use, so a typo cannot silently train on the wrong data.
"""
import re
import sys


def render(text, values):
    fields = set(re.findall(r"@([A-Z_]+)@", text))
    missing, unused = fields - set(values), set(values) - fields
    if missing or unused:
        raise SystemExit(f"fields without a value: {sorted(missing)}; values the template does not use: {sorted(unused)}")
    for k, v in values.items():
        text = text.replace(f"@{k}@", v.replace("\\n", "\n"))
    return text


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    values = dict(kv.split("=", 1) for kv in argv[3:])
    with open(argv[1]) as f:
        out = render(f.read(), values)
    with open(argv[2], "w") as f:
        f.write(out)


if __name__ == "__main__":
    main(sys.argv)
