"""Read and identify exported CANN device tasks."""
import csv
from decimal import Decimal


def device_rows(folder, filename="kernel_details.csv"):
    """Keep only CANN kernel rows. Separate memory copies and synchronization."""
    with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
        rows = []
        for entry in csv.DictReader(f):
            row = dict(name=entry["Name"], op=entry["Type"], core=entry["Accelerator Core"],
                       stream=int(entry["Stream ID"]), task=int(entry["Task ID"]),
                       start=entry["Start Time(us)"].strip())
            if entry.get("Duration(us)"):
                row["duration_us"] = entry["Duration(us)"].strip()
            for side in ("Input", "Output"):
                dims = entry[side+" Shapes"].strip()
                # Preserve empty scalar axes and optional slots, including trailing ones.
                row[side.lower()] = None if dims in ("N/A", "", "NULL") else dims.strip('"').split(";")
                for attr in ("Data Types", "Formats"):
                    field = entry.get(side+" "+attr, "").strip()
                    if field:
                        row[side.lower()+"_"+attr.lower().replace(" ", "_")] = field.split(";")
            rows.append(row)
    if not rows:
        raise ValueError("Empty device kernel export")
    return sorted(rows, key=lambda r: Decimal(r["start"]))


def device_index(folder, filename="kernel_details.csv"):
    rows = device_rows(folder, filename)
    index = {(r["stream"], r["task"], Decimal(r["start"]), r["name"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate CANN task identity")
    return index


def key(row):
    return row["name"], row["core"], row["op"]


def signature(row):
    return key(row), tuple(row["input"] or ()), tuple(row["output"] or ())
