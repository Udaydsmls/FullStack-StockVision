"""Typed hyperparameter specs.

Each model declares the knobs it exposes, with a default and a search range.
The defaults reproduce the architectures exactly as they were hard-coded
before, so ``stockvision train`` behaves the same; the DEV lab uses the
ranges for its form and for Bayesian search.
"""

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    kind: str  # "int" | "float" | "choice" | "bool"
    default: object
    low: float | None = None
    high: float | None = None
    step: float | None = None
    log: bool = False
    choices: tuple = field(default=())
    help: str = ""

    def to_dict(self):
        data = asdict(self)
        data["choices"] = list(self.choices)
        return data

    def coerce(self, value):
        """Convert a raw value (from JSON or a form) to this parameter's type."""
        if self.kind == "int":
            return int(round(float(value)))
        if self.kind == "float":
            return float(value)
        if self.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if value not in self.choices:
            # Choices may be numbers that arrived as strings.
            for choice in self.choices:
                if str(choice) == str(value):
                    return choice
            raise ValueError(f"{self.name}: {value!r} is not one of {list(self.choices)}")
        return value


def Int(name, label, default, low, high, step=1, help=""):
    return Param(name, label, "int", default, low=low, high=high, step=step, help=help)


def Float(name, label, default, low, high, log=False, help=""):
    return Param(name, label, "float", default, low=low, high=high, log=log, help=help)


def Choice(name, label, default, choices, help=""):
    return Param(name, label, "choice", default, choices=tuple(choices), help=help)


def Bool(name, label, default, help=""):
    return Param(name, label, "bool", default, help=help)


def defaults(params):
    return {p.name: p.default for p in params}


def resolve(params, values=None):
    """Defaults overlaid with ``values`` (unknown keys ignored), each coerced to its type."""
    values = values or {}
    return {p.name: p.coerce(values[p.name]) if p.name in values else p.default for p in params}
