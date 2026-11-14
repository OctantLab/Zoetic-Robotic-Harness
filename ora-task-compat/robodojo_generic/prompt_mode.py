"""Clean mode (user decision 2026-11-13): leave out every piece of advice the harness authors wrote for the model.

The harness is built to compare prompt collections, algorithms, scripts and multi-model set-ups against a baseline, so
everything of that kind must be switchable. ``--clean`` is the baseline for text: the model still gets the original task
sentence, what it needs to call a tool and read its result, and plain facts about the robot, the sensors and the limits
in force. It does not get advice, recommended workflows, warnings that steer how to solve a task, or anything that hints
at a completion condition. The tool set is a separate axis (``--toolset``, ``--no-program-tool``, ``--model-backends``).

Two ways to mark such text:

* in Python:  ``guide('advice text')`` or ``guide('advice text', 'plain replacement')``
* in manual files:  ``[[guide]]advice text[[/guide]]`` or ``[[guide|plain replacement]]advice text[[/guide]]``

With clean mode off both give back the original text unchanged (byte for byte), so runs without ``--clean`` are told
exactly what they were told before these marks existed (a test pins this). Scoring and completion conditions are in
neither mode: they may reach the model only through the long-term memory mechanism.
"""
import re

CLEAN = False
SPAN = re.compile(r'\[\[guide(?:\|(.*?))?\]\](.*?)\[\[/guide\]\]', re.S)


def configure(config):
    """Set the mode of this process from a run config; returns the mode."""
    global CLEAN
    CLEAN = bool((config or {}).get('clean_prompts'))
    return CLEAN


def guide(text, clean=''):
    return clean if CLEAN else text


def render(text):
    """Resolve [[guide]] marks of a manual file."""
    return SPAN.sub((lambda m: m.group(1) or '') if CLEAN else (lambda m: m.group(2)), text)


def strip(value, phrases):
    """Remove exact phrases from every string of a JSON-like value (tool definitions that come from upstream files)."""
    if not CLEAN: return value
    if isinstance(value, str):
        for old, new in phrases: value = value.replace(old, new)
        return value
    if isinstance(value, list): return [strip(v, phrases) for v in value]
    if isinstance(value, dict): return {k: strip(v, phrases) for k, v in value.items()}
    return value
