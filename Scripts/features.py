import math

import numpy as np
import pandas as pd

# Feature definitions used to construct the surrogate inputs.

FEATURES = ['cell_count',
 'log_cell_count',
 'domain_size_um',
 'nominal_field_V_per_m',
 'applied_voltage_V',
 'center_x',
 'center_y',
 'center_z',
 'x_norm',
 'y_norm',
 'z_norm',
 'abs_center_x',
 'abs_center_y',
 'abs_center_z',
 'rho_um',
 'rho_norm',
 'radial_unit_x',
 'radial_unit_y',
 'radial_unit_z',
 'shell_index',
 'shell_norm',
 'is_boundary_num',
 'is_non_boundary_num',
 'is_center_cell',
 'neighbor_count',
 'coordination_deficit',
 'local_density_26um_per_um3',
 'distance_to_boundary_um',
 'distance_to_aggregate_center_um',
 'aggregate_outer_radius_um',
 'time_us',
 'log10_t_us',
 't_over_pulse_width',
 'pulse_on',
 'pulse_phase_code',
 'Ex_center',
 'Ey_center',
 'Ez_center',
 'normE_center',
 'normE_center_norm',
 'field_radial_component',
 'field_axis_alignment',
 'mu_field',
 'region_class_code',
 'domain_regime_code']

ELECTRIC = ['Ex_center', 'Ey_center', 'Ez_center', 'normE_center', 'normE_center_norm', 'field_radial_component', 'field_axis_alignment', 'mu_field']

FEATURE_COLUMNS = FEATURES

CATEGORICAL_REFERENCE = {
    "region_class": {"outer": 0, "middle": 1, "inner": 2, "core": 3, "unknown": -1},
    "domain_regime": {"1mm": 1, "application_1007": 2},
    "pulse_phase": {"pre": 0, "rise": 1, "pulse": 2, "switch_off": 3, "post": 4},
}

def canonical_cell_count(dataset: str) -> int:
    return int(str(dataset).split("_")[0])

def pulse_phase(time_us: float) -> str:
    if time_us <= 0.0:
        return "pre"
    if time_us <= 2.0:
        return "rise"
    if time_us < 999.0:
        return "pulse"
    if time_us <= 1005.0:
        return "switch_off"
    return "post"

NEIGHBOR_RADIUS_UM = 26.0

def region_class(shell_index: int, max_shell_index: int) -> str:
    if max_shell_index <= 0 or shell_index == 0:
        return "outer"
    if shell_index >= max_shell_index:
        return "interior"
    return "intermediate"

def local_density_from_neighbor_count(neighbor_count: int, radius_um: float) -> float:
    sphere_volume_um3 = (4.0 / 3.0) * np.pi * (radius_um**3)
    return float(neighbor_count / sphere_volume_um3) if sphere_volume_um3 > 0.0 else float("nan")

def compute_static_features(cell_df: pd.DataFrame, dataset: str, domain_regime: str = "1mm") -> pd.DataFrame:
    df = cell_df.copy()
    cell_count = canonical_cell_count(dataset)
    outer = float(df["rho_um"].max()) if "rho_um" in df.columns else float(np.sqrt(df["center_x"] ** 2 + df["center_y"] ** 2 + df["center_z"] ** 2).max())
    if "rho_um" not in df.columns:
        df["rho_um"] = np.sqrt(df["center_x"] ** 2 + df["center_y"] ** 2 + df["center_z"] ** 2)
    df["organoid_radius_um"] = outer
    df["rho_norm"] = np.where(outer > 0, df["rho_um"] / outer, 0.0)
    for axis in ("x", "y", "z"):
        df[f"abs_center_{axis}"] = df[f"center_{axis}"].abs()
        df[f"{axis}_norm"] = np.where(outer > 0, df[f"center_{axis}"] / outer, 0.0)
    rho = df["rho_um"].astype(float)
    center = rho <= 1.0e-9
    df["is_center_cell"] = center.astype(int)
    for axis in ("x", "y", "z"):
        df[f"radial_unit_{axis}"] = np.where(center, 0.0, df[f"center_{axis}"] / rho.replace(0, np.nan))
        df[f"radial_unit_{axis}"] = df[f"radial_unit_{axis}"].fillna(0.0)
    max_shell = int(df["shell_index"].max()) if "shell_index" in df.columns and len(df) else 0
    df["shell_norm"] = df["shell_index"] / max_shell if max_shell > 0 else 0.0
    df["is_boundary_num"] = df["is_boundary"].astype(int) if "is_boundary" in df.columns else (df["shell_index"] == 0).astype(int)
    df["is_non_boundary_num"] = 1 - df["is_boundary_num"]
    if "coordination_deficit" not in df.columns:
        df["coordination_deficit"] = np.nan
    if "neighbor_count" not in df.columns:
        df["neighbor_count"] = np.nan
    if "local_density_26um_per_um3" not in df.columns:
        df["local_density_26um_per_um3"] = [
            local_density_from_neighbor_count(int(n), float(NEIGHBOR_RADIUS_UM)) if pd.notna(n) else np.nan
            for n in df["neighbor_count"]
        ]
    if "region_class" not in df.columns:
        df["region_class"] = [region_class(int(shell), max_shell) for shell in df["shell_index"]]
    df["cell_count"] = cell_count
    df["log_cell_count"] = math.log10(cell_count)
    df["domain_size_um"] = 1000.0
    df["nominal_field_V_per_m"] = 35_000.0
    df["applied_voltage_V"] = 35.0
    df["domain_regime"] = domain_regime
    df["domain_regime_code"] = CATEGORICAL_REFERENCE["domain_regime"].get(domain_regime, -1)
    df["region_class_code"] = df["region_class"].map(CATEGORICAL_REFERENCE["region_class"]).fillna(-1).astype(int)
    df["distance_to_aggregate_center_um"] = df["rho_um"]
    df["distance_to_boundary_um"] = outer - df["rho_um"]
    df["aggregate_outer_radius_um"] = outer
    return df

def add_time_field_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["time_us"] = out["time_us"].astype(float)
    out["t_sampled_us"] = out["time_us"]
    out["log10_t_us"] = np.log10(out["time_us"].clip(lower=1.0e-3))
    out["t_over_pulse_width"] = out["time_us"] / 1000.0
    out["pulse_on"] = ((out["time_us"] > 0.0) & (out["time_us"] <= 1000.0)).astype(int)
    out["pulse_phase"] = [pulse_phase(t) for t in out["time_us"]]
    out["pulse_phase_code"] = out["pulse_phase"].map(CATEGORICAL_REFERENCE["pulse_phase"]).astype(int)
    norm_e = out["normE_center"].astype(float)
    rho = out["rho_um"].astype(float)
    dot = out["Ex_center"] * out["center_x"] + out["Ey_center"] * out["center_y"] + out["Ez_center"] * out["center_z"]
    non_center = (rho > 1.0e-12) & (norm_e > 1.0e-12)
    out["field_radial_component"] = np.where(non_center, dot / rho, 0.0)
    out["mu_field"] = np.where(non_center, np.abs(dot) / (rho * norm_e), 0.0)
    out["field_axis_alignment"] = np.where(norm_e > 1.0e-12, np.abs(out["Ez_center"]) / norm_e, 0.0)
    out["normE_center_norm"] = out["normE_center"] / 35_000.0
    return out

def engineer(X, t, E):
    out = X.copy()
    ix = {k: FEATURES.index(k) for k in FEATURES}
    out[:, [ix[k] for k in ELECTRIC[:4]]] = E
    center = out[:, [ix['center_' + a] for a in 'xyz']]
    rho = out[:, ix['rho_um']]
    norm = E[:, 3]
    dot = np.sum(center * E[:, :3], axis=1)
    valid = (rho > 1e-12) & (norm > 1e-12)
    out[:, ix['normE_center_norm']] = norm / 35000
    out[:, ix['field_radial_component']] = np.divide(dot, rho, out=np.zeros(len(t)), where=valid)
    out[:, ix['field_axis_alignment']] = np.divide(abs(E[:, 2]), norm, out=np.zeros(len(t)), where=norm > 1e-12)
    out[:, ix['mu_field']] = np.divide(abs(dot), rho * norm, out=np.zeros(len(t)), where=valid)
    assert np.isfinite(out).all()
    return out
