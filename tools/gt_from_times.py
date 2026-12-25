"""Đổi GT ghi bằng thời gian (mm:ss hoặc giây) sang CSV theo frame cho eval_events.py.

Đầu vào (CSV, cột clip,vtype,start,end; dòng '#' bị bỏ qua), ví dụ:
    clip,vtype,start,end
    clip1,no_vest,0:12,0:40
Chạy: python tools/gt_from_times.py times.csv --fps 30 > data/gt_events/clip1.csv
"""
import argparse
import csv
import sys


def to_sec(s):
    sec = 0.0
    for part in s.strip().split(":"):  # "1:02:03", "2:05" hoặc "75.5"
        sec = sec * 60 + float(part)
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("times_csv")
    ap.add_argument("--fps", type=float, required=True)
    a = ap.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["clip", "vtype", "start_frame", "end_frame", "x", "y"])
    with open(a.times_csv, encoding="utf-8", newline="") as f:
        rows = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    for r in csv.DictReader(rows):
        s, e = to_sec(r["start"]), to_sec(r["end"])
        if s > e:
            sys.exit(f"{r['clip']} {r['vtype']}: start {r['start']} > end {r['end']}")
        out.writerow([r["clip"], r["vtype"], round(s * a.fps), round(e * a.fps), "", ""])


if __name__ == "__main__":
    main()
