"""HOST-PRIVATE offline comparison. Reads simulator internal state (private-physics log of a finished run).

Nothing here may be imported by the core modules, the adapters, or anything a model can call, and its output
must never be fed back to a tool or a model.  Separate directory, separate entry points, by design.
"""
