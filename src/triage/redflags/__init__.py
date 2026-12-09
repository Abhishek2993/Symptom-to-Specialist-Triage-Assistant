"""Deterministic red-flag layer (ADR 0001).

Runs before any model or LLM, on every request, and again after every answer. Nothing in this
package imports a model, makes a network call, or reads free text in a way that could *clear*
a red flag.
"""
