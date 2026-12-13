"""Silk material law and the property-table pipeline (stages B and D).

Material law
------------
Piecewise linear in engineering strain, tension only, per edge of area A:

    strain <= 0                       : force = 0            (slack threads carry nothing)
    0 < strain <= yield_strain        : force = E1 * A * strain
    yield_strain < strain <= failure  : force = E1 * A * yield_strain
                                                + E2 * A * (strain - yield_strain)
    strain > failure_strain           : force = 0, and the simulator removes the edge
                                        permanently

Conversion from reported fiber properties to the four law parameters
--------------------------------------------------------------------
The table reports, per material: elastic modulus E [GPa], tensile strength
sigma_f [GPa], extensibility (strain at break) [%] and toughness T [GJ/m^3 = GPa,
area under the stress-strain curve]. A bilinear curve through the origin, the
yield point (eps_y, E1*eps_y) and the failure point (eps_f, sigma_f) has area

    T_model = 0.5 * (eps_y * (E1 * eps_f - sigma_f) + sigma_f * eps_f)

so the conversion is

    E1             = E
    failure_strain = eps_f = strain / 100
    eps_y*         = (2*T - sigma_f*eps_f) / (E1*eps_f - sigma_f)        (toughness match)
    m              = min(sigma_f / E1, 0.9 * eps_f)
    yield_strain   = eps_y = clip(eps_y*, 0.25 * m, m)
    E2             = (sigma_f - E1*eps_y) / (eps_f - eps_y)              (hits sigma_f at eps_f)

E1, strength and strain at break are reproduced exactly; toughness is matched exactly
only when eps_y* falls inside [0.25 m, m]. Real MaSp curves have three regimes (stiff
elastic, soft yield plateau, strain stiffening), which a two-slope law cannot carry,
so this is an APPROXIMATION and the write-up must say so. The clip is a modelling
assumption, not data:
  * upper bound m keeps E2 >= 0 (no softening branch) and keeps eps_y < eps_f;
  * lower bound 0.25 m keeps the initial-modulus segment from vanishing: yield stress
    is at least a quarter of strength (or of E1*0.9*eps_f for stiffening silks).
Each silk entry in silks.json records the modelled toughness and its relative error
against the measured value, and whether the clip was active.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from contract import MATERIAL_FIELDS, N_HELDOUT, N_SILKS, RAW_TABLE, SILKS_JSON

log = logging.getLogger(__name__)

GPA: float = 1.0e9

PROPERTY_COLUMNS: tuple[str, ...] = ("strength", "strain", "E", "toughness")
SD_COLUMNS: tuple[str, ...] = ("strengthSD", "strainSD", "ESD", "toughnessSD")
ROUND_DECIMALS: int = 4
MIN_DISTINCT_MATERIALS: int = 20
YIELD_FLOOR_FRACTION: float = 0.25
YIELD_CEIL_FAILURE_FRACTION: float = 0.9


# --------------------------------------------------------------------------- law


@dataclass(frozen=True)
class LawParams:
    """Four law parameters. Moduli in GPa, strains dimensionless."""

    E1: float
    yield_strain: float
    E2: float
    failure_strain: float


def law_vector(params: LawParams) -> npt.NDArray[np.float32]:
    """Law parameters as the contract's ``material`` vector, shape (4,)."""
    return np.array([getattr(params, f) for f in MATERIAL_FIELDS], dtype=np.float32)


class MaterialLaw(Protocol):
    """Tension-only constitutive law for a thread of cross-section ``area``."""

    params: LawParams

    @property
    def failure_strain(self) -> float: ...

    def tension(
        self, strain: npt.NDArray[np.float64], area: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Axial force [N]; strain shape (..., E), area shape (E,)."""
        ...

    def energy(
        self,
        strain: npt.NDArray[np.float64],
        area: npt.NDArray[np.float64],
        rest_length: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Stored elastic energy [J] per edge, integral of tension over extension."""
        ...

    def max_tangent_modulus(self) -> float:
        """Largest slope of the stress-strain curve [Pa], for time-step selection."""
        ...


@dataclass(frozen=True)
class PiecewiseLaw:
    """The bilinear tension-only law with rupture described in the module docstring."""

    params: LawParams

    @property
    def failure_strain(self) -> float:
        return self.params.failure_strain

    def tension(
        self, strain: npt.NDArray[np.float64], area: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        p = self.params
        e1, e2 = p.E1 * GPA, p.E2 * GPA
        elastic = e1 * area * strain
        plastic = e1 * area * p.yield_strain + e2 * area * (strain - p.yield_strain)
        force = np.where(strain <= p.yield_strain, elastic, plastic)
        force = np.where(strain <= 0.0, 0.0, force)
        return np.where(strain > p.failure_strain, 0.0, force)

    def energy(
        self,
        strain: npt.NDArray[np.float64],
        area: npt.NDArray[np.float64],
        rest_length: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        p = self.params
        e1, e2 = p.E1 * GPA, p.E2 * GPA
        s = np.clip(strain, 0.0, p.failure_strain)
        ey = p.yield_strain
        below = 0.5 * e1 * s**2
        above = 0.5 * e1 * ey**2 + e1 * ey * (s - ey) + 0.5 * e2 * (s - ey) ** 2
        density = np.where(s <= ey, below, above)
        density = np.where(strain > p.failure_strain, 0.0, density)
        return density * area * rest_length

    def max_tangent_modulus(self) -> float:
        return max(self.params.E1, self.params.E2) * GPA


@dataclass(frozen=True)
class ElasticLaw:
    """Gate C2 fallback: purely elastic, E2 = E1, no rupture (failure_strain = inf)."""

    params: LawParams

    @property
    def failure_strain(self) -> float:
        return float("inf")

    def tension(
        self, strain: npt.NDArray[np.float64], area: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        return self.params.E1 * GPA * area * np.maximum(strain, 0.0)

    def energy(
        self,
        strain: npt.NDArray[np.float64],
        area: npt.NDArray[np.float64],
        rest_length: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        s = np.maximum(strain, 0.0)
        return 0.5 * self.params.E1 * GPA * s**2 * area * rest_length

    def max_tangent_modulus(self) -> float:
        return self.params.E1 * GPA


def _make_elastic(params: LawParams) -> ElasticLaw:
    return ElasticLaw(
        LawParams(E1=params.E1, yield_strain=float("inf"), E2=params.E1,
                  failure_strain=float("inf"))
    )


_MATERIAL_LAWS = {
    "piecewise": PiecewiseLaw,
    "elastic": _make_elastic,
}


def make_material_law(kind: str, params: LawParams) -> MaterialLaw:
    """Factory for the material law. ``kind`` is ``piecewise`` or ``elastic``."""
    try:
        builder = _MATERIAL_LAWS[kind]
    except KeyError:
        raise ValueError(f"unknown material law {kind!r}; known: {sorted(_MATERIAL_LAWS)}")
    return builder(params)


def analytic_tension(strain: float, area: float, p: LawParams) -> float:
    """Scalar reference implementation of the piecewise law, for gate B."""
    if strain <= 0.0 or strain > p.failure_strain:
        return 0.0
    if strain <= p.yield_strain:
        return p.E1 * GPA * area * strain
    return p.E1 * GPA * area * p.yield_strain + p.E2 * GPA * area * (strain - p.yield_strain)


# ------------------------------------------------------------------- conversion


@dataclass(frozen=True)
class Conversion:
    """Law parameters plus the diagnostics of the approximation."""

    law: LawParams
    yield_strain_unclipped: float
    clip_active: bool
    toughness_model: float
    toughness_rel_error: float


def convert_properties(
    strength: float, strain_pct: float, modulus: float, toughness: float
) -> Conversion:
    """Fiber properties (GPa, %, GPa, GJ/m^3) to law parameters; see module docstring."""
    eps_f = strain_pct / 100.0
    e1 = modulus
    denom = e1 * eps_f - strength
    eps_y_star = (2.0 * toughness - strength * eps_f) / denom if denom != 0.0 else np.inf
    m = min(strength / e1, YIELD_CEIL_FAILURE_FRACTION * eps_f)
    eps_y = float(np.clip(eps_y_star, YIELD_FLOOR_FRACTION * m, m))
    e2 = (strength - e1 * eps_y) / (eps_f - eps_y)
    t_model = 0.5 * (eps_y * (e1 * eps_f - strength) + strength * eps_f)
    return Conversion(
        law=LawParams(E1=float(e1), yield_strain=eps_y, E2=float(e2), failure_strain=eps_f),
        yield_strain_unclipped=float(eps_y_star),
        clip_active=bool(not np.isclose(eps_y, eps_y_star, rtol=1e-12, atol=0.0)),
        toughness_model=float(t_model),
        toughness_rel_error=float(abs(t_model - toughness) / toughness),
    )


# ------------------------------------------------------------- property table


class SchemaError(RuntimeError):
    """The property table is not the expected dataset."""


def load_property_table() -> pd.DataFrame:
    """Read the local snapshot; raises FileNotFoundError if absent."""
    if not RAW_TABLE.exists():
        raise FileNotFoundError(RAW_TABLE)
    return pd.read_csv(RAW_TABLE)


def check_schema(df: pd.DataFrame) -> list[str]:
    """Gate D0: list of problems with the eight required columns (empty = ok)."""
    problems: list[str] = []
    for col in PROPERTY_COLUMNS + SD_COLUMNS:
        if col not in df.columns:
            problems.append(f"missing column {col}")
        elif not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"column {col} has non-numeric dtype {df[col].dtype}")
    return problems


@dataclass(frozen=True)
class DedupResult:
    materials: pd.DataFrame  # one representative row per distinct tuple
    rows_in: int
    rows_non_null: int


def deduplicate_materials(df: pd.DataFrame) -> DedupResult:
    """Gate D1: one representative row per rounded property tuple.

    Drops rows with a null in any property column, groups by the tuple rounded to
    ``ROUND_DECIMALS``, and keeps the row with the smallest summed SD (ties: lowest
    original row index). The original row index is kept as ``source_row``.
    """
    rows_in = len(df)
    d = df.dropna(subset=list(PROPERTY_COLUMNS)).copy()
    d["source_row"] = d.index.astype(int)
    for col in PROPERTY_COLUMNS:
        d[f"{col}_r"] = d[col].round(ROUND_DECIMALS)
    d["sd_sum"] = d[list(SD_COLUMNS)].sum(axis=1, skipna=False).fillna(np.inf)
    d["group_size"] = d.groupby([f"{c}_r" for c in PROPERTY_COLUMNS])["source_row"].transform(
        "size"
    )
    d = d.sort_values(["sd_sum", "source_row"], kind="mergesort")
    reps = d.drop_duplicates(subset=[f"{c}_r" for c in PROPERTY_COLUMNS], keep="first")
    reps = reps.sort_values("source_row", kind="mergesort").reset_index(drop=True)
    return DedupResult(materials=reps, rows_in=rows_in, rows_non_null=len(d))


def property_tuple(row: pd.Series | dict) -> tuple[float, ...]:
    """Rounded (strength, strain, E, toughness) tuple: the identity of a material."""
    return tuple(round(float(row[c]), ROUND_DECIMALS) for c in PROPERTY_COLUMNS)


def _normalised_space(materials: pd.DataFrame) -> npt.NDArray[np.float64]:
    """(strength, extensibility) min-max normalised over all distinct materials, (M, 2)."""
    xy = materials[["strength", "strain"]].to_numpy(dtype=np.float64)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return (xy - lo) / (hi - lo)


@dataclass(frozen=True)
class Selection:
    indices: tuple[int, ...]      # positions in the deduplicated table, selection order
    extremes: tuple[int, ...]     # subset of indices that came from the extremes rule
    heldout: tuple[int, ...]      # (centroid silk, high-extensibility silk)


def select_silks(materials: pd.DataFrame, n: int = N_SILKS) -> Selection:
    """Pick ``n`` materials spanning strength vs extensibility, then the 2 holdouts.

    Extremes first (min/max strength, min/max extensibility), then greedy farthest-
    point fill maximising the minimum pairwise distance in normalised space. Ties
    break on the lowest index, so the choice is deterministic. Holdout by rule: the
    non-extreme silk closest to the centroid of the selection, and the silk with the
    highest extensibility.
    """
    pts = _normalised_space(materials)
    s, e = materials["strength"].to_numpy(), materials["strain"].to_numpy()
    extremes: list[int] = []
    for idx in (int(np.argmin(s)), int(np.argmax(s)), int(np.argmin(e)), int(np.argmax(e))):
        if idx not in extremes:
            extremes.append(idx)
    chosen = list(extremes)
    while len(chosen) < n:
        d = np.linalg.norm(pts[:, None, :] - pts[None, chosen, :], axis=2).min(axis=1)
        d[chosen] = -1.0
        chosen.append(int(np.argmax(d)))

    high_ext = max(chosen, key=lambda i: (e[i], -i))
    centroid = pts[chosen].mean(axis=0)
    mid_candidates = [i for i in chosen if i not in extremes]
    mid = min(mid_candidates, key=lambda i: (float(np.linalg.norm(pts[i] - centroid)), i))
    return Selection(indices=tuple(chosen), extremes=tuple(extremes), heldout=(mid, high_ext))


def build_silk_entries(materials: pd.DataFrame, sel: Selection) -> list[dict]:
    """silks.json entries, ordered by selection order, ids silk00..silk11."""
    entries: list[dict] = []
    for k, idx in enumerate(sel.indices):
        row = materials.iloc[idx]
        conv = convert_properties(
            float(row["strength"]), float(row["strain"]), float(row["E"]), float(row["toughness"])
        )
        entry = {
            "id": f"silk{k:02d}",
            "source_row": int(row["source_row"]),
            "idv": int(row["idv"]) if pd.notna(row["idv"]) else None,
            "species": f"{row['genus']} {row['species']}",
            "family": str(row["family"]),
            **asdict(conv.law),
            "measured": {c: float(row[c]) for c in PROPERTY_COLUMNS},
            "measured_sd": {c: float(row[c]) for c in SD_COLUMNS},
            "rows_sharing_tuple": int(row["group_size"]),
            "conversion": {
                "yield_strain_unclipped": conv.yield_strain_unclipped,
                "clip_active": conv.clip_active,
                "toughness_model": conv.toughness_model,
                "toughness_rel_error": conv.toughness_rel_error,
            },
            "selected_as_extreme": idx in sel.extremes,
            "heldout": idx in sel.heldout,
        }
        entries.append(entry)
    return entries


def write_silks(entries: list[dict]) -> None:
    SILKS_JSON.parent.mkdir(parents=True, exist_ok=True)
    SILKS_JSON.write_text(json.dumps({"silks": entries}, indent=2), encoding="utf-8", newline="\n")


def load_silks() -> list[dict]:
    """silks.json entries."""
    return json.loads(SILKS_JSON.read_text(encoding="utf-8"))["silks"]


def silk_law_params(entry: dict) -> LawParams:
    return LawParams(**{f: float(entry[f]) for f in MATERIAL_FIELDS})


def gate_d2_problems(entries: list[dict]) -> list[str]:
    """Holdout distinctness: no shared tuples among the 12; holdouts unlike any train."""
    problems: list[str] = []
    tuples = [property_tuple(e["measured"]) for e in entries]
    if len(set(tuples)) != len(tuples):
        problems.append("two selected silks share a property tuple")
    train = {t for t, e in zip(tuples, entries) if not e["heldout"]}
    for t, e in zip(tuples, entries):
        if e["heldout"] and t in train:
            problems.append(f"held-out {e['id']} tuple equals a training silk's tuple")
    return problems


def gate_d_problems(entries: list[dict]) -> list[str]:
    """Gate D: 12 silks, exactly 2 held out, finite law params, failure > yield."""
    problems: list[str] = []
    if len(entries) != N_SILKS:
        problems.append(f"{len(entries)} silks, expected {N_SILKS}")
    n_held = sum(bool(e["heldout"]) for e in entries)
    if n_held != N_HELDOUT:
        problems.append(f"{n_held} held out, expected {N_HELDOUT}")
    for e in entries:
        vals = [float(e[f]) for f in MATERIAL_FIELDS]
        if any(np.isnan(v) for v in vals):
            problems.append(f"{e['id']}: NaN law parameter")
        if not e["failure_strain"] > e["yield_strain"]:
            problems.append(f"{e['id']}: failure_strain <= yield_strain")
    return problems
