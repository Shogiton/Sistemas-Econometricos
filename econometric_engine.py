"""Motor econométrico reproducible para London Hedonic Intelligence.

Replica la depuración descrita en Presentacion_3.ipynb y estima M1, M2 y M3.
Incluye diagnósticos, errores robustos HC1, validación holdout y predicciones.

Uso:
    from econometric_engine import LondonHedonicEngine
    engine = LondonHedonicEngine.from_csv("London.csv")
    engine.fit()
    print(engine.summary())
    print(engine.diagnostics())
    print(engine.validation())
    print(engine.predict(area_sq_ft=1500, bedrooms=3))
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera, durbin_watson


REQUIRED_COLUMNS = [
    "price", "area_in_sq_ft", "no_of_bedrooms",
    "no_of_bathrooms", "no_of_receptions",
]


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "MAE_GBP": float(mean_absolute_error(actual, predicted)),
        "RMSE_GBP": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2_level": float(r2_score(actual, predicted)),
    }


@dataclass
class LondonHedonicEngine:
    raw: pd.DataFrame
    data: pd.DataFrame
    q99: float
    models: dict[str, Any] | None = None
    robust_models: dict[str, Any] | None = None

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "LondonHedonicEngine":
        raw = pd.read_csv(csv_path)
        raw.columns = (
            raw.columns.str.strip().str.lower().str.replace(" ", "_")
            .str.replace("[^a-z0-9_]", "", regex=True)
        )
        missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"Faltan columnas requeridas: {missing}")

        subset = raw[REQUIRED_COLUMNS].dropna().copy()
        positive = subset[(subset > 0).all(axis=1)].copy()
        if positive.empty:
            raise ValueError("No hay observaciones positivas para estimar los modelos.")
        q99 = float(positive["price"].quantile(0.99))
        data = positive[positive["price"] <= q99].reset_index(drop=True).copy()
        data["log_price"] = np.log(data["price"])
        data["log_area"] = np.log(data["area_in_sq_ft"])
        data["log_bedrooms"] = np.log(data["no_of_bedrooms"])
        return cls(raw=raw, data=data, q99=q99)

    def fit(self) -> "LondonHedonicEngine":
        d = self.data
        # Bathrooms y Receptions se excluyen porque son duplicados exactos
        # de Bedrooms en la muestra depurada.
        x1 = sm.add_constant(d[["area_in_sq_ft"]], has_constant="add")
        x2 = sm.add_constant(d[["area_in_sq_ft", "no_of_bedrooms"]], has_constant="add")
        x3 = sm.add_constant(d[["log_area", "log_bedrooms"]], has_constant="add")
        self.models = {
            "M1": sm.OLS(d["price"], x1).fit(),
            "M2": sm.OLS(d["price"], x2).fit(),
            "M3": sm.OLS(d["log_price"], x3).fit(),
        }
        self.robust_models = {
            name: model.get_robustcov_results(cov_type="HC1")
            for name, model in self.models.items()
        }
        return self

    def _require_fit(self) -> None:
        if self.models is None or self.robust_models is None:
            raise RuntimeError("Primero ejecuta engine.fit().")

    def summary(self) -> dict[str, Any]:
        self._require_fit()
        result: dict[str, Any] = {
            "sample": {
                "raw_rows": int(len(self.raw)),
                "after_dropna": int(len(self.raw[REQUIRED_COLUMNS].dropna())),
                "after_positive_filter": int((self.raw[REQUIRED_COLUMNS].dropna() > 0).all(axis=1).sum()),
                "final_rows": int(len(self.data)),
                "price_q99_cutoff": self.q99,
                "bedrooms_bathrooms_identical": bool((self.data.no_of_bedrooms == self.data.no_of_bathrooms).all()),
                "bedrooms_receptions_identical": bool((self.data.no_of_bedrooms == self.data.no_of_receptions).all()),
                "bathrooms_receptions_identical": bool((self.data.no_of_bathrooms == self.data.no_of_receptions).all()),
            },
            "descriptive_means": {
                "price_GBP": float(self.data.price.mean()),
                "area_sq_ft": float(self.data.area_in_sq_ft.mean()),
                "bedrooms": float(self.data.no_of_bedrooms.mean()),
            },
            "models": {},
        }
        for name, model in self.models.items():
            result["models"][name] = {
                "dependent_variable": "log_price" if name == "M3" else "price",
                "n": int(model.nobs),
                "coefficients": {k: float(v) for k, v in model.params.items()},
                "standard_errors_classical": {k: float(v) for k, v in model.bse.items()},
                "standard_errors_HC1": {
                    k: float(v) for k, v in zip(model.model.exog_names, self.robust_models[name].bse)
                },
                "pvalues_HC1": {
                    k: float(v) for k, v in zip(model.model.exog_names, self.robust_models[name].pvalues)
                },
                "r_squared": float(model.rsquared),
                "r_squared_adjusted": float(model.rsquared_adj),
                "rmse_model_scale": float(np.sqrt(model.mse_resid)),
                "f_statistic": float(model.fvalue),
                "f_pvalue": float(model.f_pvalue),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "log_likelihood": float(model.llf),
            }
        return result

    def diagnostics(self) -> dict[str, Any]:
        self._require_fit()
        out: dict[str, Any] = {}
        for name, model in self.models.items():
            resid = np.asarray(model.resid)
            exog = np.asarray(model.model.exog)
            names = list(model.model.exog_names)
            vif = {}
            for i, col in enumerate(names):
                if col != "const":
                    vif[col] = float(variance_inflation_factor(exog, i))
            jb_stat, jb_p, skew, kurtosis = jarque_bera(resid)
            bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(resid, exog)
            robust = self.robust_models[name]
            out[name] = {
                "VIF": vif,
                "durbin_watson": float(durbin_watson(resid)),
                "jarque_bera": {
                    "statistic": float(jb_stat), "p_value": float(jb_p),
                    "skewness": float(skew), "kurtosis": float(kurtosis),
                },
                "breusch_pagan": {
                    "LM_statistic": float(bp_lm), "LM_p_value": float(bp_lm_p),
                    "F_statistic": float(bp_f), "F_p_value": float(bp_f_p),
                },
                "HC1_coefficients": {
                    col: {
                        "coefficient": float(model.params[col]),
                        "robust_se": float(robust.bse[i]),
                        "t": float(robust.tvalues[i]),
                        "p_value": float(robust.pvalues[i]),
                    }
                    for i, col in enumerate(names)
                },
            }
        return out

    def validation(self, test_size: float = 0.20, random_state: int = 42) -> dict[str, Any]:
        """Holdout aleatorio reproducible sobre la muestra ya depurada.

        La depuración y el umbral p99 replican el notebook y se aplican antes
        de dividir. En un estudio predictivo definitivo, el umbral también
        debería estimarse solo con entrenamiento para evitar fuga de datos.
        """
        d = self.data.copy()
        train, test = train_test_split(d, test_size=test_size, random_state=random_state)
        specs = {
            "M1": (["area_in_sq_ft"], "price", False),
            "M2": (["area_in_sq_ft", "no_of_bedrooms"], "price", False),
            "M3": (["log_area", "log_bedrooms"], "log_price", True),
        }
        output: dict[str, Any] = {
            "method": "train_test_split aleatorio",
            "test_size": test_size,
            "random_state": random_state,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "models": {},
        }
        for name, (features, target, is_log) in specs.items():
            x_train = sm.add_constant(train[features], has_constant="add")
            x_test = sm.add_constant(test[features], has_constant="add")
            fitted = sm.OLS(train[target], x_train).fit()
            predicted = np.asarray(fitted.predict(x_test))
            actual_price = np.asarray(test["price"])
            if not is_log:
                output["models"][name] = _metrics(actual_price, predicted)
            else:
                residuals = np.asarray(fitted.resid)
                duan_factor = float(np.mean(np.exp(residuals)))
                lognormal_factor = float(np.exp(fitted.mse_resid / 2.0))
                median_pred = np.exp(predicted)
                duan_pred = median_pred * duan_factor
                lognormal_pred = median_pred * lognormal_factor
                output["models"][name] = {
                    "log_scale": {
                        "MAE_log": float(mean_absolute_error(test.log_price, predicted)),
                        "RMSE_log": float(np.sqrt(mean_squared_error(test.log_price, predicted))),
                        "R2_log": float(r2_score(test.log_price, predicted)),
                    },
                    "naive_exponentiation": _metrics(actual_price, median_pred),
                    "duan_smearing": {
                        "factor": duan_factor,
                        **_metrics(actual_price, duan_pred),
                    },
                    "lognormal_correction": {
                        "factor": lognormal_factor,
                        "residual_variance": float(fitted.mse_resid),
                        **_metrics(actual_price, lognormal_pred),
                    },
                }
        return output

    @staticmethod
    def _interval(model: Any, row: pd.DataFrame, alpha: float = 0.05) -> dict[str, float]:
        """Intervalos aproximados: IC de la media con covarianza HC1; IP con sigma² clásica."""
        names = list(model.model.exog_names)
        x = np.asarray(row[names], dtype=float).reshape(-1)
        beta = np.asarray(model.params, dtype=float)
        cov_hc1 = np.asarray(model.get_robustcov_results(cov_type="HC1").cov_params(), dtype=float)
        mean = float(x @ beta)
        var_mean = float(x @ cov_hc1 @ x)
        var_mean = max(var_mean, 0.0)
        sigma2 = float(model.mse_resid)
        critical = float(t.ppf(1 - alpha / 2, model.df_resid))
        se_mean = np.sqrt(var_mean)
        se_prediction = np.sqrt(var_mean + sigma2)
        prediction_lower = float(mean - critical * se_prediction)
        prediction_upper = float(mean + critical * se_prediction)
        return {
            "mean": float(mean),
            "mean_ci_lower": float(mean - critical * se_mean),
            "mean_ci_upper": float(mean + critical * se_mean),
            "prediction_lower": prediction_lower,
            "prediction_upper": prediction_upper,
            "prediction_lower_nonnegative_display": float(max(0.0, prediction_lower)),
            "confidence_level": float(1 - alpha),
        }

    def predict(self, area_sq_ft: float, bedrooms: int, alpha: float = 0.05) -> dict[str, Any]:
        self._require_fit()
        if area_sq_ft <= 0 or bedrooms <= 0:
            raise ValueError("El área y los dormitorios deben ser mayores que cero.")
        row1 = pd.DataFrame({"const": [1.0], "area_in_sq_ft": [float(area_sq_ft)]})
        row2 = pd.DataFrame({"const": [1.0], "area_in_sq_ft": [float(area_sq_ft)], "no_of_bedrooms": [float(bedrooms)]})
        row3 = pd.DataFrame({"const": [1.0], "log_area": [float(np.log(area_sq_ft))], "log_bedrooms": [float(np.log(bedrooms))]})
        i1 = self._interval(self.models["M1"], row1, alpha)
        i2 = self._interval(self.models["M2"], row2, alpha)
        i3 = self._interval(self.models["M3"], row3, alpha)

        # Retransformación M3: factores estimados con residuos del modelo completo.
        resid = np.asarray(self.models["M3"].resid)
        duan_factor = float(np.mean(np.exp(resid)))
        lognormal_factor = float(np.exp(self.models["M3"].mse_resid / 2.0))
        base = float(np.exp(i3["mean"]))
        m3 = {
            "log_prediction": i3,
            "duan_smearing": {
                "factor": duan_factor,
                "point_estimate_GBP": base * duan_factor,
                "mean_ci_GBP": [float(np.exp(i3["mean_ci_lower"]) * duan_factor), float(np.exp(i3["mean_ci_upper"]) * duan_factor)],
                "prediction_interval_GBP_log_transformed": [float(np.exp(i3["prediction_lower"])), float(np.exp(i3["prediction_upper"]))],
            },
            "lognormal_correction": {
                "factor": lognormal_factor,
                "point_estimate_GBP": base * lognormal_factor,
                "mean_ci_GBP": [float(np.exp(i3["mean_ci_lower"]) * lognormal_factor), float(np.exp(i3["mean_ci_upper"]) * lognormal_factor)],
                "prediction_interval_GBP_log_transformed": [float(np.exp(i3["prediction_lower"])), float(np.exp(i3["prediction_upper"]))],
            },
        }
        return {
            "inputs": {"area_sq_ft": float(area_sq_ft), "bedrooms": int(bedrooms)},
            "confidence_level": 1 - alpha,
            "M1_GBP": i1,
            "M2_GBP": i2,
            "M3": m3,
            "notes": [
                "Los IC de la media usan la matriz de covarianza robusta HC1.",
                "Los IP de M1/M2 son aproximaciones t con varianza residual clásica; HC1 no corrige por sí sola la heterocedasticidad para predicción individual.",
                "Los intervalos M3 se calculan en logaritmos y se exponencian; son aproximados y deben interpretarse con cautela por la heterocedasticidad detectada.",
                "Duan y lognormal corrigen el punto estimado y el IC retrans formado; el IP se muestra transformado desde la escala log sin factor de media.",
            ],
        }

    def export_results(self, output_path: str | Path) -> None:
        self._require_fit()
        payload = {
            "summary": self.summary(),
            "diagnostics": self.diagnostics(),
            "validation": self.validation(),
        }
        Path(output_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Verificación econométrica London Hedonic Intelligence")
    parser.add_argument("csv", nargs="?", default="London.csv", help="Ruta al archivo London.csv")
    parser.add_argument("--json", default="resultados_verificacion.json", help="Archivo JSON de resultados")
    args = parser.parse_args()
    engine = LondonHedonicEngine.from_csv(args.csv).fit()
    engine.export_results(args.json)
    print(json.dumps({"summary": engine.summary(), "diagnostics": engine.diagnostics(), "validation": engine.validation()}, indent=2, ensure_ascii=False))
    print(f"\nResultados guardados en: {args.json}")
