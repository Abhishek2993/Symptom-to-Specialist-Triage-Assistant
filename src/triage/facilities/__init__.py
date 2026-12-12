"""Facility finder (Phase 6): nearby facilities for the recommended specialist and urgency.

Location is used for one request and never stored (ADR 0002, ADR 0009). External providers
only ever see a coarsened search area; exact distances are computed locally.
"""
