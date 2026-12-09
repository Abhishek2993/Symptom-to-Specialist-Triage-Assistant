"""Core domain vocabulary shared by every layer of the system."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class Urgency(IntEnum):
    """Triage urgency level.

    Ordered so that ``max()`` over several sources (red-flag rules, the risk-weighted
    differential, an LLM escalation) always yields the *most* urgent level. This ordering
    is what makes the "can only escalate, never de-escalate" policy trivial to enforce.
    """

    ROUTINE = 0  # book an appointment
    URGENT = 1  # see a doctor within 24 hours
    EMERGENCY = 2  # go to the emergency department / call an ambulance now


class Specialist(StrEnum):
    """Specialist types the system can recommend.

    Kept deliberately coarse: these are the categories a user can actually search for
    in a facility directory, not sub-specialties.
    """

    GENERAL_PHYSICIAN = "general_physician"
    EMERGENCY_MEDICINE = "emergency_medicine"
    CARDIOLOGIST = "cardiologist"
    PULMONOLOGIST = "pulmonologist"
    ENT = "ent"
    NEUROLOGIST = "neurologist"
    GASTROENTEROLOGIST = "gastroenterologist"
    INFECTIOUS_DISEASE = "infectious_disease"
    RHEUMATOLOGIST = "rheumatologist"
    PSYCHIATRIST = "psychiatrist"
    GENERAL_SURGEON = "general_surgeon"
    ONCOLOGIST = "oncologist"
    HEMATOLOGIST = "hematologist"
    ORTHOPEDIST = "orthopedist"
    PEDIATRICIAN = "pediatrician"
    ALLERGIST = "allergist"
