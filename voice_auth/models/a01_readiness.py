"""Readiness rules for the A01-scoped LFCC-GMM and the validated ECAPA-TDNN speaker check.

Both rules are fail-closed and read only registry records (``models`` table); they never change
a threshold. Every limit is re-checked here from the constants below, so a record cannot make a
check READY by carrying different limits.

LFCC-GMM, A01 scope (docs/a01_scope.md, section 3), two levels:

* **Dataset A01 READY**: a registered record with ``scope = "A01"`` for the deployed model version
  whose dev calibration (D1) and independent A01 evaluation (D2 EER <= 5%, D3 FAR <= 10%) were made
  at the configured LLR threshold.
* **Operationally READY**: Dataset A01 READY **and** a registered microphone validation at the same
  threshold (M1 FRR <= 5%, M2 rejection <= 10%, M3 >= 30 recordings from >= 5 speakers).

Only operational readiness lets the anti-spoofing check be used for authentication.

ECAPA-TDNN (docs/sv_scope.md, section 6): READY only with a registered ``speaker_ecapa_validation``
record for the configured method and threshold, from the held-out protocol, with V1 FAR <= 1%,
V2 FRR <= 5%, V3 >= 20 speakers and >= 200 genuine trials, validated on data other than the
calibration data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

A01_SCOPE = "A01"
SCOPE_STATEMENT = "A01 only. A02-A06 and unknown attacks are not covered."
A01_LIMITS = {"D2_a01_eer_max": 0.05, "D3_a01_far_max": 0.10, "M1_frr_max": 0.05,
              "M2_mic_rejection_max": 0.10, "M3_min_recordings": 30, "M3_min_speakers": 5}
SV_RECORD_NAME = "speaker_ecapa_validation"
SV_LIMITS = {"V1_far_max": 0.01, "V2_frr_max": 0.05, "V3_min_speakers": 20, "V3_min_genuine": 200}
TOLERANCE = 1e-6


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _same(value: Any, threshold: float) -> bool:
    v = _num(value)
    return v is not None and math.isclose(v, threshold, rel_tol=0.0, abs_tol=TOLERANCE)


@dataclass(frozen=True)
class A01Readiness:
    dataset_ready: bool
    operational_ready: bool
    dataset_problem: str | None
    mic_problem: str | None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def problem(self) -> str | None:
        """Why authentication may not use the check (None only when operationally READY)."""
        if self.operational_ready:
            return None
        if not self.dataset_ready:
            return f"Dataset A01 NOT READY: {self.dataset_problem}"
        return f"Dataset A01 READY; operationally NOT READY: {self.mic_problem}"

    def summary(self) -> str:
        d = self.details
        dataset = (f"Dataset A01 READY (independent A01 EER {d['a01_eer']:.2%}, A01 FAR {d['a01_far']:.2%} "
                   f"at LLR {d['threshold']:g})" if self.dataset_ready else "Dataset A01 NOT READY")
        if self.operational_ready:
            mic = f"microphone validated (FRR {d['mic_frr']:.1%}, {d['mic_n']} recordings, {d['mic_speakers']} speakers)"
        elif self.dataset_ready:
            mic = f"microphone validation: {self.mic_problem}"
        else:
            mic = "microphone validation not assessed"
        return f"{dataset}; {mic}."


def is_a01_record(record: dict[str, Any] | None) -> bool:
    return isinstance(record, dict) and isinstance(record.get("metrics"), dict) \
        and record["metrics"].get("scope") == A01_SCOPE


def a01_readiness(record: dict[str, Any] | None, version: str, threshold: float) -> A01Readiness:
    """Evaluate an ``antispoof_lfcc_gmm`` registry record against the locked A01 criteria."""
    if record is None:
        return A01Readiness(False, False, "no A01 calibration/evaluation is registered for this model", None)
    if record.get("version") != version:
        return A01Readiness(False, False, f"the registered record is for version {record.get('version')!r}, "
                                          f"not {version!r}", None)
    m = record.get("metrics") or {}
    if m.get("scope") != A01_SCOPE:
        return A01Readiness(False, False, "the registered record is not an A01-scope record", None)
    cal, ds = m.get("calibration") or {}, m.get("dataset") or {}
    details: dict[str, Any] = {"threshold": threshold}
    problem = None
    if cal.get("partition") != "dev" or cal.get("attack") != A01_SCOPE or not cal.get("n"):
        problem = "D1: no dev A01 calibration is recorded"
    elif not _same(cal.get("threshold"), threshold):
        problem = (f"the configured LLR threshold {threshold:g} is not the dev-calibrated A01 threshold "
                   f"({cal.get('threshold')})")
    elif not _same(ds.get("threshold"), threshold) or not ds.get("n_spoof"):
        problem = f"the independent A01 evaluation was not made at LLR {threshold:g}"
    else:
        eer, far = _num(ds.get("a01_eer")), _num(ds.get("a01_far"))
        details.update(a01_eer=eer, a01_far=far, n_spoof=ds.get("n_spoof"))
        if eer is None or far is None:
            problem = "the A01 evaluation record has no valid EER/FAR"
        elif eer > A01_LIMITS["D2_a01_eer_max"]:
            problem = f"D2: independent A01 EER {eer:.2%} exceeds {A01_LIMITS['D2_a01_eer_max']:.0%}"
        elif far > A01_LIMITS["D3_a01_far_max"]:
            problem = f"D3: A01 FAR {far:.2%} at T exceeds {A01_LIMITS['D3_a01_far_max']:.0%}"
    if problem:
        return A01Readiness(False, False, problem, None, details)

    mic = m.get("mic")
    mic_problem = None
    if not isinstance(mic, dict):
        mic_problem = (f"no microphone validation is registered (M1-M3 need >= {A01_LIMITS['M3_min_recordings']} "
                       f"fresh genuine recordings from >= {A01_LIMITS['M3_min_speakers']} speakers)")
    elif not _same(mic.get("threshold"), threshold):
        mic_problem = f"the microphone validation was not made at LLR {threshold:g}"
    else:
        frr, n, spk = _num(mic.get("frr")), mic.get("n"), mic.get("speakers")
        details.update(mic_frr=frr, mic_n=n, mic_speakers=spk)
        if frr is None or not isinstance(n, int) or not isinstance(spk, int):
            mic_problem = "the microphone validation record is incomplete"
        elif n < A01_LIMITS["M3_min_recordings"] or spk < A01_LIMITS["M3_min_speakers"]:
            mic_problem = f"M3: {n} recordings from {spk} speakers is below the minimum"
        elif frr > A01_LIMITS["M1_frr_max"]:
            mic_problem = f"M1: microphone FRR {frr:.1%} exceeds {A01_LIMITS['M1_frr_max']:.0%}"
        elif frr > A01_LIMITS["M2_mic_rejection_max"]:  # implied by M1; kept because it was agreed separately
            mic_problem = f"M2: microphone rejection {frr:.1%} exceeds {A01_LIMITS['M2_mic_rejection_max']:.0%}"
    return A01Readiness(True, mic_problem is None, None, mic_problem, details)


def sv_validation_problem(record: dict[str, Any] | None, method: str, threshold: float) -> str | None:
    """Why the ECAPA threshold is not validated, or None if a passing held-out validation is registered."""
    if record is None:
        return "no passing held-out validation is registered (docs/sv_scope.md)"
    if record.get("version") != method:
        return f"the registered validation is for {record.get('version')!r}, not {method!r}"
    m = record.get("metrics") or {}
    if not _same(m.get("threshold"), threshold):
        return f"threshold {threshold:g} was not validated (the validation used {m.get('threshold')})"
    src, cal = str(m.get("source", "")), str(m.get("calibration_source", ""))
    if not src or src == cal:
        return "the validation does not use data other than the calibration data"
    if "eval" in src.lower().split("_") and src.lower().startswith("asvspoof"):
        return "the validation used ASVspoof evaluation data, which is not allowed"
    v = m.get("validation") or {}
    far, frr = _num(v.get("far")), _num(v.get("frr"))
    n_spk, n_gen = v.get("n_speakers"), v.get("n_genuine")
    if far is None or frr is None or not isinstance(n_spk, int) or not isinstance(n_gen, int):
        return "the validation record is incomplete"
    if n_spk < SV_LIMITS["V3_min_speakers"] or n_gen < SV_LIMITS["V3_min_genuine"]:
        return f"V3: {n_spk} speakers / {n_gen} genuine trials is below the minimum"
    if far > SV_LIMITS["V1_far_max"]:
        return f"V1: held-out FAR {far:.2%} exceeds {SV_LIMITS['V1_far_max']:.0%}"
    if frr > SV_LIMITS["V2_frr_max"]:
        return f"V2: held-out FRR {frr:.1%} exceeds {SV_LIMITS['V2_frr_max']:.0%}"
    return None
