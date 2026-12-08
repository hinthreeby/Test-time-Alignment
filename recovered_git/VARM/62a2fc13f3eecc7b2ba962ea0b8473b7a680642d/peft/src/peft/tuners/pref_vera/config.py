from dataclasses import dataclass, field
from typing import Literal, Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class PrefVeraConfig(PeftConfig):
    """
    Configuration for Preference-conditioned VeRA.

    Formula:
        Delta W(alpha) = diag(b) B diag(D alpha) A

    A, B:
        Fixed shared random projections.

    b, D:
        Trainable parameters.

    alpha:
        Runtime preference vector.
    """

    r: int = field(
        default=8,
        metadata={"help": "Rank of the shared random projection."},
    )

    obj_num: int = field(
        default=2,
        metadata={"help": "Number of objectives in the preference vector."},
    )

    target_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={"help": "Modules to replace with PrefVeRA layers."},
    )

    vera_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout applied before projection A."},
    )

    d_initial: float = field(
        default=0.1,
        metadata={"help": "Initial value of every column of D."},
    )

    pref_vec_init: Optional[list[float]] = field(
        default=None,
        metadata={"help": "Initial preference vector."},
    )

    projection_prng_key: int = field(
        default=0,
        metadata={"help": "Seed used to initialize fixed A and B."},
    )

    bias: Literal["none"] = field(
        default="none",
        metadata={"help": "Only bias='none' is supported."},
    )

    modules_to_save: Optional[list[str]] = field(
        default=None,
        metadata={"help": "Additional trainable modules to save."},
    )

    layers_to_transform: Optional[Union[list[int], int]] = field(default=None)
    layers_pattern: Optional[Union[list[str], str]] = field(default=None)

    def __post_init__(self):
        self.peft_type = PeftType.PREF_VERA

        if self.r <= 0:
            raise ValueError("`r` must be greater than zero.")

        if self.obj_num <= 0:
            raise ValueError("`obj_num` must be greater than zero.")

        if not 0.0 <= self.vera_dropout < 1.0:
            raise ValueError("`vera_dropout` must be in [0, 1).")

        if self.bias != "none":
            raise ValueError("PrefVeRA currently supports only bias='none'.")

        if self.pref_vec_init is None:
            self.pref_vec_init = [
                1.0 / self.obj_num
                for _ in range(self.obj_num)
            ]

        if len(self.pref_vec_init) != self.obj_num:
            raise ValueError(
                "`pref_vec_init` length must equal `obj_num`: "
                f"{len(self.pref_vec_init)} != {self.obj_num}"
            )

        if any(value < 0 for value in self.pref_vec_init):
            raise ValueError("Preference values must be non-negative.")

        pref_sum = sum(self.pref_vec_init)
        if pref_sum <= 0:
            raise ValueError("Preference vector must have a positive sum.")

        self.pref_vec_init = [
            float(value) / pref_sum
            for value in self.pref_vec_init
        ]

        if isinstance(self.target_modules, list):
            self.target_modules = set(self.target_modules)
