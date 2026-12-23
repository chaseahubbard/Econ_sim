"""Initial occupations (task clusters) and consumer sectors.

Every occupation has a requirement vector over four skill dimensions
``[cognitive, social, physical, creative]`` (weights sum to 1) and a complexity on a
0..1 scale. AI can perform an occupation's work when its capability in the dimensions the
occupation uses exceeds that complexity. Human productivity in a job depends on how well
the worker's ability vector matches the requirement vector, more steeply so for complex work.

Sectors produce one consumer good each from a CES bundle of occupations (task weights).
"""
from __future__ import annotations

DIMS = ("cognitive", "social", "physical", "creative")

# name: (requirements [cog, soc, phys, cre], complexity)
OCCUPATIONS = {
    "Data entry clerk":        ((0.70, 0.10, 0.10, 0.10), 0.22),
    "Bookkeeper":              ((0.80, 0.10, 0.00, 0.10), 0.32),
    "Customer service rep":    ((0.40, 0.50, 0.00, 0.10), 0.32),
    "Administrative assistant": ((0.50, 0.35, 0.05, 0.10), 0.35),
    "Cashier / retail sales":  ((0.20, 0.50, 0.25, 0.05), 0.28),
    "Software developer":      ((0.75, 0.05, 0.00, 0.20), 0.62),
    "Financial analyst":       ((0.80, 0.15, 0.00, 0.05), 0.60),
    "Lawyer":                  ((0.60, 0.30, 0.00, 0.10), 0.72),
    "Accountant / auditor":    ((0.80, 0.15, 0.00, 0.05), 0.50),
    "Engineer":                ((0.65, 0.10, 0.10, 0.15), 0.70),
    "Scientist / researcher":  ((0.70, 0.05, 0.05, 0.20), 0.85),
    "Manager":                 ((0.40, 0.45, 0.00, 0.15), 0.70),
    "Marketing specialist":    ((0.35, 0.40, 0.00, 0.25), 0.50),
    "Writer / journalist":     ((0.40, 0.15, 0.00, 0.45), 0.50),
    "Designer / artist":       ((0.20, 0.10, 0.10, 0.60), 0.55),
    "Teacher":                 ((0.40, 0.45, 0.05, 0.10), 0.60),
    "Physician":               ((0.60, 0.30, 0.10, 0.00), 0.85),
    "Nurse":                   ((0.35, 0.35, 0.30, 0.00), 0.60),
    "Care aide":               ((0.10, 0.50, 0.40, 0.00), 0.45),
    "Therapist / counselor":   ((0.30, 0.65, 0.00, 0.05), 0.72),
    "Hospitality server":      ((0.10, 0.50, 0.35, 0.05), 0.35),
    "Chef / cook":             ((0.10, 0.10, 0.50, 0.30), 0.45),
    "Farm worker":             ((0.10, 0.00, 0.85, 0.05), 0.40),
    "Construction worker":     ((0.15, 0.05, 0.80, 0.00), 0.50),
    "Skilled trades":          ((0.30, 0.10, 0.60, 0.00), 0.60),
    "Assembly worker":         ((0.10, 0.00, 0.85, 0.05), 0.30),
    "Machinist / technician":  ((0.35, 0.00, 0.60, 0.05), 0.50),
    "Driver / courier":        ((0.20, 0.05, 0.75, 0.00), 0.40),
    "Warehouse worker":        ((0.05, 0.00, 0.95, 0.00), 0.30),
    "Cleaner / janitor":       ((0.05, 0.05, 0.90, 0.00), 0.35),
    # Created by AI diffusion itself: supervising, integrating and auditing AI systems.
    "AI operations":           ((0.70, 0.15, 0.00, 0.15), 0.65),
}

AI_OPS = "AI operations"

# Sectors: (essential, subsistence weight, discretionary budget share, gov share, tasks)
SECTORS = {
    "Food & agriculture": (True, 0.40, 0.08, 0.00, {
        "Farm worker": 0.34, "Assembly worker": 0.10, "Driver / courier": 0.12, "Warehouse worker": 0.08,
        "Cashier / retail sales": 0.12, "Manager": 0.06, "Bookkeeper": 0.04, "Engineer": 0.03,
        "Scientist / researcher": 0.02, "Machinist / technician": 0.05, "Administrative assistant": 0.04,
    }),
    "Housing & utilities": (True, 0.60, 0.12, 0.00, {
        "Construction worker": 0.30, "Skilled trades": 0.20, "Engineer": 0.08, "Manager": 0.07,
        "Administrative assistant": 0.06, "Customer service rep": 0.07, "Cleaner / janitor": 0.08,
        "Bookkeeper": 0.04, "Lawyer": 0.03, "Financial analyst": 0.03, "Machinist / technician": 0.04,
    }),
    "Manufactured goods": (False, 0.0, 0.18, 0.05, {
        "Assembly worker": 0.25, "Machinist / technician": 0.15, "Engineer": 0.12, "Warehouse worker": 0.10,
        "Driver / courier": 0.08, "Manager": 0.06, "Designer / artist": 0.05, "Cashier / retail sales": 0.08,
        "Software developer": 0.04, "Administrative assistant": 0.03, "Marketing specialist": 0.04,
    }),
    "Health & care": (False, 0.0, 0.16, 0.50, {
        "Nurse": 0.25, "Physician": 0.15, "Care aide": 0.20, "Therapist / counselor": 0.06,
        "Administrative assistant": 0.08, "Data entry clerk": 0.04, "Cleaner / janitor": 0.05, "Manager": 0.05,
        "Scientist / researcher": 0.04, "Customer service rep": 0.04, "Bookkeeper": 0.04,
    }),
    "Education": (False, 0.0, 0.06, 0.35, {
        "Teacher": 0.50, "Administrative assistant": 0.10, "Manager": 0.07, "Scientist / researcher": 0.08,
        "Writer / journalist": 0.05, "Cleaner / janitor": 0.06, "Therapist / counselor": 0.06,
        "Software developer": 0.04, "Designer / artist": 0.04,
    }),
    "Professional & financial": (False, 0.0, 0.12, 0.10, {
        "Lawyer": 0.15, "Accountant / auditor": 0.15, "Financial analyst": 0.15, "Software developer": 0.12,
        "Manager": 0.10, "Administrative assistant": 0.08, "Data entry clerk": 0.07,
        "Customer service rep": 0.08, "Marketing specialist": 0.06, "Bookkeeper": 0.04,
    }),
    "Media & digital": (False, 0.0, 0.12, 0.0, {
        "Software developer": 0.25, "Writer / journalist": 0.15, "Designer / artist": 0.20,
        "Marketing specialist": 0.12, "Engineer": 0.05, "Manager": 0.08, "Customer service rep": 0.08,
        "Data entry clerk": 0.03, "Administrative assistant": 0.04,
    }),
    "Hospitality & leisure": (False, 0.0, 0.16, 0.0, {
        "Hospitality server": 0.30, "Chef / cook": 0.25, "Cleaner / janitor": 0.10, "Cashier / retail sales": 0.10,
        "Manager": 0.08, "Marketing specialist": 0.05, "Administrative assistant": 0.04, "Designer / artist": 0.03,
        "Customer service rep": 0.05,
    }),
}

# Where the AI sector's hardware/energy spending lands.
AI_SUPPLY_SECTORS = {"Manufactured goods": 0.6, "Housing & utilities": 0.4}

# --------------------------------------------------------------------------------------
# Extended model only
# --------------------------------------------------------------------------------------
# Share of a sector's unit cost that is (energy, imported inputs) in the starting economy.
# Housing & utilities carries households' own heating and power bills.
INPUT_SHARES = {
    "Food & agriculture": (0.070, 0.15),
    "Housing & utilities": (0.110, 0.11),
    "Manufactured goods": (0.060, 0.34),
    "Health & care": (0.020, 0.10),
    "Education": (0.020, 0.04),
    "Professional & financial": (0.010, 0.06),
    "Media & digital": (0.015, 0.09),
    "Hospitality & leisure": (0.035, 0.11),
}
NEW_SECTOR_INPUTS = (0.015, 0.10)

# What the rest of the world buys, what firms buy when they invest, what energy producers buy,
# and what defence money is spent on.
EXPORT_SECTORS = {"Manufactured goods": 0.50, "Professional & financial": 0.18, "Media & digital": 0.12,
                  "Food & agriculture": 0.10, "Hospitality & leisure": 0.10}
CAPITAL_SECTORS = {"Manufactured goods": 0.42, "Housing & utilities": 0.38, "Professional & financial": 0.12,
                   "Media & digital": 0.08}
ENERGY_SUPPLY_SECTORS = {"Manufactured goods": 0.45, "Housing & utilities": 0.35, "Professional & financial": 0.20}
DEFENCE_SECTORS = {"Manufactured goods": 0.65, "Professional & financial": 0.20, "Food & agriculture": 0.05,
                   "Health & care": 0.10}
