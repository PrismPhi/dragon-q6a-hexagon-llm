#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Context length validation shared by the Bonsai CLI and server scripts."""
import argparse


def context_size(value) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("context length must be a positive integer") from exc
    if not 1 <= number <= 2147483392:
        raise argparse.ArgumentTypeError("context length must be between 1 and 2147483392")
    return ((number + 255) // 256) * 256
