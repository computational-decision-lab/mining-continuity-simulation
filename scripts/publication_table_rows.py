"""Presentation-only grouping for frozen mining study table rows.

Numeric strings pass through unchanged. These helpers run after aggregation;
they neither estimate results nor round values.
"""
import re


def feedback_rows(raw):
    output = []
    previous = None
    for line in raw.splitlines():
        if "&" not in line:
            continue
        cells = [cell.strip() for cell in line.removesuffix(r"\\").split("&")]
        if len(cells) != 7:
            raise ValueError(f"Expected seven feedback cells: {line}")
        world, spread, capacity, activity, conditional, idle, hhi = cells
        if world != previous:
            if previous is not None:
                output.append(r"\addlinespace[4pt]")
            output.append(r"\multicolumn{7}{@{}l}{\itshape " + world + r"} \\")
            output.append(r"\addlinespace[1pt]")
            previous = world
        match = re.fullmatch(r"(\S+)\s+\((\d+/\d+)\)", hhi)
        if not match:
            raise ValueError(f"Missing eligible-path count: {hhi}")
        output.append(" & ".join([spread, capacity, activity, conditional, idle,
                                  match[1], match[2]]) + r" \\")
    return "\n".join(output) + "\n\\bottomrule\n"


def cost_rows(raw):
    output = []
    previous = None
    for line in raw.splitlines():
        if "&" not in line:
            continue
        label, values = line.split("&", 1)
        environment, label = label.strip().split(", ", 1)
        if environment not in ("Calibration", "Later fees"):
            raise ValueError(f"Unexpected fee environment: {environment}")
        if environment != previous:
            if previous is not None:
                output.append(r"\addlinespace[4pt]")
            heading = "Calibration fees" if environment == "Calibration" else environment
            output.append(r"\multicolumn{5}{@{}l}{\itshape " + heading + r"} \\")
            output.append(r"\addlinespace[1pt]")
            previous = environment
        output.append(label[0].upper() + label[1:] + " &" + values)
        output.append(r"\addlinespace[2pt]")
    return "\n".join(output[:-1]) + "\n\\bottomrule\n"
