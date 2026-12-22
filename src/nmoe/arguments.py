"""Shared model selection for inference, training and checkpoint tools."""

import argparse

from .catalog import model_key


def _parse_model(value):
    try:
        return model_key(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_model(parser, *, required=True, description=None):
    parser.add_argument(
        "--model",
        metavar="MODEL",
        type=_parse_model,
        required=required,
        help=description
        or "Model ID from 'nmoe list', e.g. Qwen3.5-35B-A3B, or its Hub repository.",
    )
