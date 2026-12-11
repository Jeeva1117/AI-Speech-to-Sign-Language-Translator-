"""
SignAI ASL Signing Space & Kinematic Constraint Engine
======================================================
Defines the front-facing signing volume coordinates and kinematic angular bounds
for the Tahin 3D humanoid rig to guarantee that:
1. Both hands sign strictly in front of the avatar torso (+Z world, Z in [0.10, 0.75]).
2. No hand swings behind the back or through the torso.
3. Left and right arm lateral and elevation ranges maintain natural anatomical limits.
"""

from dataclasses import dataclass
from typing import Dict, Any, Tuple


@dataclass
class Point3D:
    x: float
    y: float
    z: float


@dataclass
class SigningSpaceBounds:
    x_min: float = -0.55  # Left lateral limit
    x_max: float = 0.55   # Right lateral limit
    y_min: float = 0.85   # Waist / belt level
    y_max: float = 1.85   # Head crown / salute level
    z_min: float = 0.10   # Strictly in front of chest plane (Z >= +0.10m)
    z_max: float = 0.75   # Outward reach towards camera


class SigningSpaceConstraint:
    def __init__(self, bounds: SigningSpaceBounds = SigningSpaceBounds()):
        self.bounds = bounds

    def is_point_in_signing_space(self, point: Point3D) -> bool:
        return (
            self.bounds.x_min <= point.x <= self.bounds.x_max
            and self.bounds.y_min <= point.y <= self.bounds.y_max
            and self.bounds.z_min <= point.z <= self.bounds.z_max
        )

    def clamp_to_signing_space(self, point: Point3D) -> Point3D:
        return Point3D(
            x=max(self.bounds.x_min, min(self.bounds.x_max, point.x)),
            y=max(self.bounds.y_min, min(self.bounds.y_max, point.y)),
            z=max(self.bounds.z_min, min(self.bounds.z_max, point.z)),
        )

    def validate_angles(self, side: str, angles: Dict[str, float]) -> Dict[str, float]:
        """
        Validate and clamp bone Euler rotation angles for Tahin rig:
        - RightArm_039: Negative UZ rotates arm forward into front volume.
                        Positive UZ is strictly forbidden (swings arm behind back).
        - LeftArm_013:  Positive UZ rotates arm forward into front volume.
                        Negative UZ is strictly forbidden (swings arm behind back).
        """
        out = dict(angles)
        uz = out.get("uz", 0.0)

        if side == "right":
            # Forbid positive UZ
            if uz > 0.0:
                uz = -abs(uz)
            out["uz"] = max(-1.20, min(-0.15, uz))
        elif side == "left":
            # Forbid negative UZ
            if uz < 0.0:
                uz = abs(uz)
            out["uz"] = max(0.15, min(1.20, uz))

        return out
