#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import argparse

# Intermediate class to parse arguments
class InputParser(argparse.ArgumentParser):
    def __init__(self):
        super().__init__(
            description="Testing script for HPC Stencil coursework",
            fromfile_prefix_chars='@',
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

        # verbose output
        self.add_argument("--verbose", action='store_true')

        # % tolerance
        self.add_argument(
            "--tolerance",
            default=1,
            type=int,
            help="Absolute tolerance to match against reference results",
        )

        # Reference results
        self.add_argument(
            "--ref-stencil-file",
            required=True,
            help="reference stencil.pgm results file",
        )

        # Calculated results
        self.add_argument(
            "--stencil-file",
            required=True,
            help="calculated stencil.pgm results file",
        )

parser = InputParser()
parsed_args = parser.parse_args()

# Open reference and input files
with open(parsed_args.ref_stencil_file, "rb") as stencil_ref, open(parsed_args.stencil_file, "rb") as stencil_res:
    
    # Read PGM header lines (skip possible comment lines)
    def read_pgm_header(f):
        header = []
        while len(header) < 4:
            line = f.readline()
            if not line:
                raise ValueError("Unexpected end of file while reading header")
            if line.startswith(b"#"):  # skip comment lines
                continue
            header.extend(line.split())
        return header

    ref_format, ref_nx, ref_ny, ref_depth = read_pgm_header(stencil_ref)
    fmt, nx, ny, depth = read_pgm_header(stencil_res)

    if not (fmt == ref_format == b"P5"):
        print("Error: incorrect file format")
        sys.exit(1)
    if not (depth == ref_depth == b"255"):
        print("Error: incorrect depth value")
        sys.exit(1)
    if not (nx == ref_nx and ny == ref_ny):
        print("Error: image sizes do not match")
        sys.exit(1)

    ref_nx, ref_ny = int(ref_nx), int(ref_ny)

    # Compare images
    passed = True
    for j in range(ref_ny):
        ref_row = stencil_ref.read(ref_nx)
        val_row = stencil_res.read(ref_nx)

        for i, (ref_val, val) in enumerate(zip(ref_row, val_row)):
            if abs(ref_val - val) > parsed_args.tolerance:
                passed = False
                if parsed_args.verbose:
                    print(f"Values differ at ({i}, {j}): ref={ref_val}, res={val}")

print("-" * 80)
if passed:
    print(f"Comparison passed: images match with tolerance +/- {parsed_args.tolerance}")
else:
    print("Comparison failed")
print("-" * 80)
