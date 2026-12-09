"""Root-locus plotting and classical feature calculations for Compensator Design Lab."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment, root as solve_root

LOCUS_COLOR = "#1769aa"  # Keep every root-locus branch the same color.


def _trim(p):
    p = np.asarray(p, dtype=float).ravel()
    p = np.trim_zeros(p, "f")
    return p if p.size else np.array([0.0])


def _roots_at_gain(num, den, gain):
    return np.roots(np.polyadd(_trim(den), gain * _trim(num)))


def _track(num, den, gains):
    """Track closed-loop roots between adjacent gains using minimum-distance assignment."""
    roots0 = np.asarray(np.roots(_trim(den)), dtype=complex)
    roots0 = roots0[np.lexsort((roots0.imag, roots0.real))]
    paths = np.empty((len(roots0), len(gains)), dtype=complex)
    paths[:, 0] = roots0
    previous = roots0
    for j, k in enumerate(gains[1:], start=1):
        current = _roots_at_gain(num, den, k)
        cost = np.abs(previous[:, None] - current[None, :])
        rows, cols = linear_sum_assignment(cost)
        ordered = np.empty_like(previous)
        ordered[rows] = current[cols]
        paths[:, j] = ordered
        previous = ordered
    return paths


def _angle_deg(v):
    return float(np.degrees(np.angle(v)))


def _departure_angles(poles, zeros):
    out = []
    for i, pole in enumerate(poles):
        if abs(pole.imag) < 1e-7:
            continue
        zsum = sum(_angle_deg(pole - z) for z in zeros)
        psum = sum(_angle_deg(pole - p) for j, p in enumerate(poles) if j != i)
        out.append((pole, (180.0 + zsum - psum) % 360.0))
    return out


def _arrival_angles(poles, zeros):
    out = []
    for i, zero in enumerate(zeros):
        if abs(zero.imag) < 1e-7:
            continue
        zsum = sum(_angle_deg(zero - z) for j, z in enumerate(zeros) if j != i)
        psum = sum(_angle_deg(zero - p) for p in poles)
        out.append((zero, (180.0 - zsum + psum) % 360.0))
    return out


def _break_points(num, den, gain_sign=1):
    # dK/ds = 0 for K(s) = -D(s)/N(s).
    numerator = np.polysub(np.polymul(np.polyder(den), num),
                           np.polymul(den, np.polyder(num)))
    candidates = np.roots(_trim(numerator)) if len(_trim(numerator)) > 1 else []
    valid = []
    for s in candidates:
        if abs(s.imag) > 1e-6:
            continue
        sv = float(s.real)
        nv, dv = np.polyval(num, sv), np.polyval(den, sv)
        if abs(nv) < 1e-10:
            continue
        kval = -dv / nv
        if np.isfinite(kval) and kval * gain_sign > 1e-8:
            valid.append((sv, float(kval)))
    return valid


def _jw_crossings(num, den, paths, gains):
    """Find positive-frequency imaginary-axis crossings; refine sampled brackets numerically."""
    guesses = []
    for branch in paths:
        for j in range(len(gains) - 1):
            a, b = branch[j], branch[j + 1]
            if a.real == 0 or a.real * b.real < 0:
                frac = 0.0 if a.real == 0 else abs(a.real) / (abs(a.real) + abs(b.real))
                pole_guess = a + frac * (b - a)
                gain_guess = gains[j] + frac * (gains[j + 1] - gains[j])
                if pole_guess.imag > 1e-5:
                    guesses.append((float(pole_guess.imag), float(gain_guess)))
    unique = []
    for w0, k0 in sorted(guesses):
        if unique and abs(w0 - unique[-1][0]) < 1e-2 and abs(k0 - unique[-1][1]) < 1e-1:
            continue
        # Solve Re[D(jw)+K*N(jw)] = Im[...] = 0 for (w, K).
        def equations(v):
            w, k = v
            value = np.polyval(den, 1j * w) + k * np.polyval(num, 1j * w)
            return [value.real, value.imag]
        refined = solve_root(equations, [w0, k0])
        if refined.success and refined.x[0] > 0 and refined.x[1] > 0:
            unique.append((float(refined.x[0]), float(refined.x[1])))
        else:
            unique.append((w0, k0))
    return unique


def _real_axis_segments(poles, zeros, xmin, xmax):
    points = sorted([float(p.real) for p in poles if abs(p.imag) < 1e-6] +
                    [float(z.real) for z in zeros if abs(z.imag) < 1e-6])
    bounds = [xmin] + points + [xmax]
    segments = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left < 1e-7:
            continue
        mid = (left + right) / 2
        count = sum(p.real > mid and abs(p.imag) < 1e-6 for p in poles) + \
                sum(z.real > mid and abs(z.imag) < 1e-6 for z in zeros)
        if count % 2:
            segments.append((left, right))
    return segments


def plot_root_locus(num, den, title="Root Locus", k_max=1e4, include_negative=False):
    """Return (figure, summary). Positive-K locus is solid; negative-K is dashed."""
    num, den = _trim(num), _trim(den)
    poles, zeros = np.roots(den), np.roots(num) if len(num) > 1 else np.array([], dtype=complex)
    n, m = len(poles), len(zeros)
    if n == 0:
        raise ValueError("The open-loop denominator must have at least one pole.")

    k_max = max(float(k_max), 1e-3)
    gains_pos = np.r_[0.0, np.geomspace(max(k_max * 1e-7, 1e-7), k_max, 650)]
    paths_pos = _track(num, den, gains_pos)

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    # Positive-gain branches: deliberately one consistent color.
    for branch in paths_pos:
        ax.plot(branch.real, branch.imag, color=LOCUS_COLOR, lw=2.0, alpha=0.95)
        idx = int(0.58 * (len(branch) - 1))
        if idx + 2 < len(branch):
            ax.annotate("", xy=(branch[idx + 2].real, branch[idx + 2].imag),
                        xytext=(branch[idx].real, branch[idx].imag),
                        arrowprops=dict(arrowstyle="->", color=LOCUS_COLOR, lw=1.7))

    # Optional negative-gain branches, same locus color but dashed.
    paths_neg = None
    if include_negative:
        gains_neg = -gains_pos
        paths_neg = _track(num, den, gains_neg)
        for b_i, branch in enumerate(paths_neg):
            ax.plot(branch.real, branch.imag, color=LOCUS_COLOR, lw=2.4, ls="--", alpha=0.95,
                    zorder=7, label="Negative-K locus (dashed)" if b_i == 0 else None)
            idx = int(0.58 * (len(branch) - 1))
            if idx + 2 < len(branch):
                ax.annotate("", xy=(branch[idx + 2].real, branch[idx + 2].imag),
                            xytext=(branch[idx].real, branch[idx].imag),
                            arrowprops=dict(arrowstyle="->", color=LOCUS_COLOR, lw=1.4))

    # Axis limits from locus plus pole/zero locations.
    all_re = np.r_[paths_pos.real.ravel(), poles.real, zeros.real if len(zeros) else []]
    all_im = np.r_[paths_pos.imag.ravel(), poles.imag, zeros.imag if len(zeros) else []]
    span = max(np.ptp(all_re), np.ptp(all_im), 2.0)
    xmargin = max(0.5, 0.14 * max(np.ptp(all_re), 2.0))
    ymargin = max(0.5, 0.14 * max(np.ptp(all_im), 2.0))
    xmin, xmax = min(all_re.min(), -0.5) - xmargin, max(all_re.max(), 0.5) + xmargin
    ymin, ymax = min(all_im.min(), -0.5) - ymargin, max(all_im.max(), 0.5) + ymargin

    # Negative-K branches mostly run along the real axis and off to large |s|,
    # so give the view some extra room on each side when they are shown.
    if include_negative:
        xr = xmax - xmin
        xmin, xmax = xmin - 0.25 * xr, xmax + 0.35 * xr

    # Active real-axis portions for positive K.
    real_segments = _real_axis_segments(poles, zeros, xmin, xmax)
    for seg_i, (left, right) in enumerate(real_segments):
        ax.plot([left, right], [0, 0], color="#16a085", lw=5, alpha=0.45,
                solid_capstyle="butt",
                label="Positive-K real-axis segment" if seg_i == 0 else None)

    # Poles and zeros with exact coordinates.
    ax.scatter(poles.real, poles.imag, marker="x", s=105, linewidths=2.5,
               color="#d62728", zorder=6, label="Open-loop poles")
    if len(zeros):
        ax.scatter(zeros.real, zeros.imag, marker="o", s=105, facecolors="none",
                   edgecolors="#9467bd", linewidths=2.2, zorder=6, label="Open-loop zeros")
    for i, p in enumerate(poles, 1):
        ax.annotate(f"p{i} = {p.real:.3g}{p.imag:+.3g}j", (p.real, p.imag),
                    xytext=(7, 8 + 12 * (i - 1)), textcoords="offset points",
                    fontsize=8, color="#a51c30")
    for i, z in enumerate(zeros, 1):
        ax.annotate(f"z{i} = {z.real:.3g}{z.imag:+.3g}j", (z.real, z.imag),
                    xytext=(7, -15), textcoords="offset points", fontsize=8, color="#6f42a5")

    # Asymptotes and centroid.
    asymptote_info = None
    q = n - m
    if q > 0:
        centroid = (np.sum(poles) - np.sum(zeros)) / q
        angles = [(2 * k + 1) * 180.0 / q for k in range(q)]
        ray_len = 0.9 * span
        for angle in angles:
            rad = np.radians(angle)
            end = centroid + ray_len * (np.cos(rad) + 1j * np.sin(rad))
            ax.plot([centroid.real, end.real], [centroid.imag, end.imag],
                    ls="--", lw=1.4, color="#e67e22", alpha=0.9)
        ax.scatter([centroid.real], [centroid.imag], marker="D", s=55,
                   color="#e67e22", zorder=7, label="Asymptote centroid")
        ax.annotate(f"σ = {centroid.real:.3g}", (centroid.real, 0),
                    xytext=(4, 12), textcoords="offset points", color="#b85c00", fontsize=9)
        asymptote_info = (float(centroid.real), angles)

    # Breakaway / entry candidates from dK/ds = 0.
    breakpoints = _break_points(num, den, gain_sign=1)
    for sbr, kval in breakpoints:
        ax.scatter([sbr], [0], marker="*", s=180, color="#f1c40f",
                   edgecolors="#7d6608", zorder=8, label="Breakaway / entry" if sbr == breakpoints[0][0] else None)
        ax.annotate(f"s={sbr:.3g}\nK={kval:.3g}", (sbr, 0), xytext=(5, 18),
                    textcoords="offset points", fontsize=8, color="#8a6d00")

    # Departure and arrival angles.
    departures = _departure_angles(poles, zeros)
    arrivals = _arrival_angles(poles, zeros)
    for p, angle in departures:
        ax.annotate(f"φdp={angle:.1f}°", (p.real, p.imag), xytext=(9, -20),
                    textcoords="offset points", fontsize=8, color="#008c95")
    for z, angle in arrivals:
        ax.annotate(f"φaz={angle:.1f}°", (z.real, z.imag), xytext=(9, 10),
                    textcoords="offset points", fontsize=8, color="#008c95")

    # Imaginary-axis crossings and estimated critical gain.
    crossings = _jw_crossings(num, den, paths_pos, gains_pos)
    for w, kval in crossings:
        ax.scatter([0, 0], [w, -w], marker="s", s=65, color="#ff7f0e",
                   edgecolors="#7f3b08", zorder=9,
                   label="jω-axis crossing" if w == crossings[0][0] else None)
        ax.annotate(f"±j{w:.3g}\nKx≈{kval:.3g}", (0, w), xytext=(8, 7),
                    textcoords="offset points", fontsize=8, color="#b45309")

    ax.axhline(0, color="#333333", lw=0.9)
    ax.axvline(0, color="#333333", lw=1.1, ls=":")
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Real axis, σ (1/s)"); ax.set_ylabel("Imaginary axis, jω (rad/s)")
    ax.set_title(title, fontsize=14, weight="bold")
    ax.grid(True, ls=":", alpha=0.55)
    ax.set_aspect("auto")
    ax.legend(loc="best", fontsize=8, framealpha=0.92)
    fig.tight_layout()

    summary = {
        "poles": poles, "zeros": zeros, "asymptotes": asymptote_info,
        "breakpoints": breakpoints, "departures": departures,
        "arrivals": arrivals, "jw_crossings": crossings,
        "positive_gain_range": (0.0, k_max),
        "negative_gain_included": bool(include_negative),
    }
    return fig, summary
