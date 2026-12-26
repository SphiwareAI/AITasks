
"""
PHASE 1: EINSTEIN-WEYL BACKGROUND ON dS2 x S2
================================================

Derives the background Einstein-Weyl couplings from the
mixed-index field equations.

Action:
    S = integral sqrt(-g) [R - 2 Lambda - alpha C^2]

Field equation:
    E_mu_nu = G_mu_nu + Lambda g_mu_nu - 4 alpha B_mu_nu

Public interface:
    solve_phase1(K, q, verbose=False)

This file is self-contained and has no local package dependencies.
"""

import sympy as sp
from sympy.simplify.fu import fu


# ============================================================
# 1. MATHEMATICAL CONVENTIONS
# ============================================================

DIM = 4
HALF = sp.Rational(1, 2)

COORDINATE_NAMES = ("tau", "chi", "theta", "varphi")


# ============================================================
# 2. PARAMETER VALIDATION
# ============================================================

def validate_parameters(K, q):
    """
    Convert numerical inputs to exact SymPy rationals.

    Required domain:
        K > 0
        -1 < q < 1
        q != 0

    The nonzero-q condition ensures that alpha is uniquely
    determined by the background field equations.
    """

    try:
        K = sp.Rational(str(K))
        q = sp.Rational(str(q))
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            "K and q must be valid numerical values."
        ) from exc

    if K.is_real is False or q.is_real is False:
        raise ValueError("K and q must be real.")

    if K.is_number and K <= 0:
        raise ValueError("K must be strictly positive.")

    if q.is_number and not (-1 < q < 1):
        raise ValueError("q must satisfy -1 < q < 1.")

    if q.is_number and q == 0:
        raise ValueError(
            "q=0 does not determine alpha uniquely."
        )

    if not K.is_number or not q.is_number:
        raise ValueError(
            "K and q must be numerical inputs."
        )

    return sp.simplify(K), sp.simplify(q)


def background_parameters(K, q):
    """
    Construct the background curvature parameters.
    """

    K, q = validate_parameters(K, q)

    k1 = sp.simplify(K * (1 + q) / 2)
    k2 = sp.simplify(K * (1 - q) / 2)

    radius_squared = sp.simplify(1 / k2)

    return {
        "K": K,
        "q": q,
        "k1": k1,
        "k2": k2,
        "radius_squared": radius_squared,
        "scalar_curvature": sp.simplify(2 * K),
    }


# ============================================================
# 3. SYMBOLIC SIMPLIFICATION
# ============================================================

def simplify_geometry(expr):
    """
    Geometry-aware symbolic simplification.

    Supports scalar expressions, matrices, lists and tuples.
    """

    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(simplify_geometry)

    if isinstance(expr, list):
        return [
            simplify_geometry(value)
            for value in expr
        ]

    if isinstance(expr, tuple):
        return tuple(
            simplify_geometry(value)
            for value in expr
        )

    expr = sp.sympify(expr)

    if expr == 0:
        return sp.S.Zero

    combined = sp.cancel(sp.together(expr))

    candidates = [
        sp.simplify(expr),
        sp.trigsimp(combined),
        sp.trigsimp(fu(expr)),
        sp.trigsimp(fu(combined)),
        sp.trigsimp(fu(sp.trigsimp(combined))),
    ]

    simplified_candidates = []

    for candidate in candidates:
        candidate = sp.simplify(candidate)

        if candidate == 0:
            return sp.S.Zero

        simplified_candidates.append(candidate)

    return min(
        simplified_candidates,
        key=lambda candidate: (
            sp.count_ops(candidate),
            len(str(candidate)),
        ),
    )


def zero_test(expression):
    """
    Robust symbolic zero test.

    Supports SymPy expressions, matrices, lists and tuples.
    """

    if isinstance(expression, sp.MatrixBase):
        return all(
            zero_test(value)
            for value in expression
        )

    if isinstance(expression, (list, tuple)):
        return all(
            zero_test(value)
            for value in expression
        )

    expr = sp.sympify(expression)

    if expr == 0:
        return True

    candidates = [
        sp.simplify(expr),
        sp.trigsimp(expr),
        sp.trigsimp(sp.expand_trig(expr)),
        sp.trigsimp(fu(expr)),
        sp.trigsimp(sp.cancel(sp.together(expr))),
        sp.simplify(sp.trigsimp(sp.expand_trig(expr))),
    ]

    return any(
        candidate == 0
        for candidate in candidates
    )


# ============================================================
# 4. BACKGROUND GEOMETRY
# ============================================================

def build_background_geometry(
    K,
    q,
    verify=True,
    Lambda=None,
    alpha=None,
):
    """
    Construct the dS2 x S2 background geometry.

    Riemann convention:
        R^a_bcd =
            d_c Gamma^a_db
            - d_d Gamma^a_cb
            + Gamma^a_ce Gamma^e_db
            - Gamma^a_de Gamma^e_cb

    Ricci convention:
        R_bd = R^a_bad

    Bach convention:
        B_mn = nabla^r nabla^s C_mrns
               + 1/2 R^rs C_mrns

    Lambda and alpha remain symbolic.
    """

    params = background_parameters(K, q)

    K = params["K"]
    q = params["q"]
    k1 = params["k1"]
    k2 = params["k2"]
    r2 = params["radius_squared"]

    if Lambda is None:
        Lambda = sp.Symbol("Lambda", real=True)

    if alpha is None:
        alpha = sp.Symbol("alpha", real=True)

    tau, chi, theta, varphi = sp.symbols(
        "tau chi theta varphi",
        real=True,
    )

    X = (tau, chi, theta, varphi)
    idx = range(DIM)

    def derivative(expr, mu):
        return sp.diff(expr, X[mu])

    def simp(expr):
        return simplify_geometry(expr)

    # --------------------------------------------------------
    # Metric and inverse metric
    # --------------------------------------------------------

    metric = sp.diag(
        -1 / (k1 * sp.cos(tau)**2),
         1 / (k1 * sp.cos(tau)**2),
         r2,
         r2 * sp.sin(theta)**2,
    )

    inverse_metric = sp.diag(
        -k1 * sp.cos(tau)**2,
         k1 * sp.cos(tau)**2,
         1 / r2,
         1 / (r2 * sp.sin(theta)**2),
    )

    metric = simp(metric)
    inverse_metric = simp(inverse_metric)

    # --------------------------------------------------------
    # Christoffel symbols
    #
    # Gamma[a][b][c] = Gamma^a_bc
    # --------------------------------------------------------

    Gamma = [
        [
            [
                simp(
                    HALF * sum(
                        inverse_metric[a, e] * (
                            derivative(metric[e, c], b)
                            + derivative(metric[e, b], c)
                            - derivative(metric[b, c], e)
                        )
                        for e in idx
                    )
                )
                for c in idx
            ]
            for b in idx
        ]
        for a in idx
    ]

    # --------------------------------------------------------
    # Riemann tensor
    #
    # Riemann_up[a][b][c][d] = R^a_bcd
    # --------------------------------------------------------

    def calculate_riemann_up(a, b, c, d):

        value = (
            derivative(Gamma[a][d][b], c)
            - derivative(Gamma[a][c][b], d)
        )

        for e in idx:
            value += (
                Gamma[a][c][e] * Gamma[e][d][b]
                - Gamma[a][d][e] * Gamma[e][c][b]
            )

        return simp(value)

    Riemann_up = [
        [
            [
                [
                    calculate_riemann_up(a, b, c, d)
                    for d in idx
                ]
                for c in idx
            ]
            for b in idx
        ]
        for a in idx
    ]

    # Lower the first Riemann index.
    # The metric is diagonal.

    Riemann_down = [
        [
            [
                [
                    simp(
                        metric[a, a] * Riemann_up[a][b][c][d]
                    )
                    for d in idx
                ]
                for c in idx
            ]
            for b in idx
        ]
        for a in idx
    ]

    # --------------------------------------------------------
    # Ricci tensor and Ricci scalar
    #
    # R_bd = R^a_bad
    # --------------------------------------------------------

    Ricci = sp.Matrix(
        DIM,
        DIM,
        lambda b, d: simp(
            sum(
                Riemann_up[a][b][a][d]
                for a in idx
            )
        ),
    )

    scalar_curvature = simp(
        sum(
            inverse_metric[a, a] * Ricci[a, a]
            for a in idx
        )
    )

    # --------------------------------------------------------
    # Weyl tensor
    # --------------------------------------------------------

    Weyl = [
        [
            [
                [
                    simp(
                        Riemann_down[m][n][r][s]

                        - HALF * (
                            metric[m, r] * Ricci[s, n]
                            - metric[m, s] * Ricci[r, n]
                            - metric[n, r] * Ricci[s, m]
                            + metric[n, s] * Ricci[r, m]
                        )

                        + scalar_curvature / 6 * (
                            metric[m, r] * metric[s, n]
                            - metric[m, s] * metric[r, n]
                        )
                    )
                    for s in idx
                ]
                for r in idx
            ]
            for n in idx
        ]
        for m in idx
    ]

    # --------------------------------------------------------
    # Covariant derivative of the Weyl tensor
    #
    # nabla_mu C_abcd =
    #     partial_mu C_abcd
    #     - Gamma^e_mu_a C_ebcd
    #     - Gamma^e_mu_b C_aecd
    #     - Gamma^e_mu_c C_abed
    #     - Gamma^e_mu_d C_abce
    # --------------------------------------------------------

    checks = {}
    covariant_Weyl_residuals = []

    if verify:

        for mu in idx:
            for a in idx:
                for b in idx:
                    for c in idx:
                        for d in idx:

                            value = derivative(
                                Weyl[a][b][c][d],
                                mu,
                            )

                            for slot, index_value in enumerate(
                                (a, b, c, d)
                            ):

                                for ell in idx:

                                    replacement = [
                                        a, b, c, d
                                    ]

                                    replacement[slot] = ell

                                    value -= (
                                        Gamma[ell][mu][index_value]
                                        * Weyl[
                                            replacement[0]
                                        ][
                                            replacement[1]
                                        ][
                                            replacement[2]
                                        ][
                                            replacement[3]
                                        ]
                                    )

                            covariant_Weyl_residuals.append(
                                simp(value)
                            )

        checks[
            "Covariantly constant Weyl tensor"
        ] = zero_test(covariant_Weyl_residuals)

        if not checks[
            "Covariantly constant Weyl tensor"
        ]:

            nonzero_residuals = [
                value
                for value in covariant_Weyl_residuals
                if not zero_test(value)
            ]

            raise AssertionError(
                "The background Weyl tensor is not covariantly "
                "constant. The algebraic-only Bach expression "
                "cannot be used. "
                f"Nonzero residuals: {nonzero_residuals[:5]}"
            )

    # --------------------------------------------------------
    # Bach tensor
    #
    # B_mn = nabla^r nabla^s C_mrns
    #        + 1/2 R^rs C_mrns
    #
    # The derivative contribution vanishes after verifying
    # covariant constancy of the Weyl tensor.
    # --------------------------------------------------------

    Ricci_up = simp(
        inverse_metric * Ricci * inverse_metric
    )

    Bach_derivative = sp.zeros(DIM, DIM)

    Bach_algebraic = sp.Matrix(
        DIM,
        DIM,
        lambda m, n: simp(
            HALF * sum(
                Ricci_up[r, s] * Weyl[m][r][n][s]
                for r in idx
                for s in idx
            )
        ),
    )

    Bach = simp(
        Bach_derivative + Bach_algebraic
    )

    Bach_mixed = simp(
        inverse_metric * Bach
    )

    # --------------------------------------------------------
    # Expected tensors for independent consistency checks
    # --------------------------------------------------------

    Ricci_expected = sp.diag(
        k1 * metric[0, 0],
        k1 * metric[1, 1],
        k2 * metric[2, 2],
        k2 * metric[3, 3],
    )

    Ricci_expected = simp(Ricci_expected)

    bach_value = simp(K**2 * q / 6)

    Bach_mixed_expected = sp.diag(
        bach_value,
        bach_value,
        -bach_value,
        -bach_value,
    )

    Bach_mixed_expected = simp(
        Bach_mixed_expected
    )

    Einstein_mixed = simp(
        inverse_metric * Ricci
        - scalar_curvature / 2 * sp.eye(DIM)
    )

    # --------------------------------------------------------
    # Mixed Einstein-Weyl field equation
    # --------------------------------------------------------

    Field_equation_mixed = simp(
        Einstein_mixed
        + Lambda * sp.eye(DIM)
        - 4 * alpha * Bach_mixed
    )

    # --------------------------------------------------------
    # Geometric verification
    # --------------------------------------------------------

    checks["Ricci tensor"] = zero_test(
        simp(Ricci - Ricci_expected)
    )

    checks["Ricci scalar"] = zero_test(
        scalar_curvature - 2 * K
    )

    checks["Weyl C0101"] = zero_test(
        Weyl[0][1][0][1]
        - K * metric[0, 0] * metric[1, 1] / 3
    )

    Weyl_trace_residuals = [
        simp(
            sum(
                inverse_metric[a, a] * Weyl[a][b][a][d]
                for a in idx
            )
        )
        for b in idx
        for d in idx
    ]

    checks["Weyl trace"] = zero_test(
        Weyl_trace_residuals
    )

    checks["Bach derivative contribution"] = zero_test(
        Bach_derivative
    )

    checks["Bach tensor"] = zero_test(
        simp(Bach_mixed - Bach_mixed_expected)
    )

    checks["Bach tensor is traceless"] = zero_test(
        sp.trace(Bach_mixed)
    )

    # --------------------------------------------------------
    # Return geometry
    # --------------------------------------------------------

    return {
        "parameters": params,
        "Lambda_symbol": Lambda,
        "alpha_symbol": alpha,
        "coordinates": X,
        "metric": metric,
        "inverse_metric": inverse_metric,
        "christoffel": Gamma,
        "riemann_up": Riemann_up,
        "riemann_down": Riemann_down,
        "ricci": Ricci,
        "scalar_curvature": scalar_curvature,
        "weyl": Weyl,
        "ricci_up": Ricci_up,
        "covariant_weyl_residuals": (
            covariant_Weyl_residuals
        ),
        "bach_derivative": Bach_derivative,
        "bach_algebraic": Bach_algebraic,
        "bach": Bach,
        "bach_mixed": Bach_mixed,
        "bach_mixed_expected": Bach_mixed_expected,
        "einstein_mixed": Einstein_mixed,
        "field_equation_mixed": Field_equation_mixed,
        "checks": checks,
    }


# ============================================================
# 5. PHASE 1 SOLVER
# ============================================================

def solve_phase1(K, q, verbose=False):
    """
    Derive and verify the Phase 1 Einstein-Weyl background.

    Parameters
    ----------
    K : numeric
        Positive total background curvature.

    q : numeric
        Curvature asymmetry parameter:
            -1 < q < 1
            q != 0

    verbose : bool
        Print derivation and verification results.

    Returns
    -------
    dict
        Derived couplings, background tensors, field equations,
        and verification results.
    """

    # --------------------------------------------------------
    # 1. Geometric background parameters
    # --------------------------------------------------------

    params = background_parameters(K, q)

    K = params["K"]
    q = params["q"]

    k1 = params["k1"]
    k2 = params["k2"]

    # --------------------------------------------------------
    # 2. Independent symbolic coupling unknowns
    # --------------------------------------------------------

    Lambda_symbol = sp.Symbol(
        "Lambda",
        real=True,
    )

    alpha_symbol = sp.Symbol(
        "alpha",
        real=True,
    )

    # --------------------------------------------------------
    # 3. Construct geometry and symbolic field equations
    # --------------------------------------------------------

    geometry = build_background_geometry(
        K=K,
        q=q,
        verify=True,
        Lambda=Lambda_symbol,
        alpha=alpha_symbol,
    )

    E_mixed = geometry["field_equation_mixed"]

    # --------------------------------------------------------
    # 4. Extract independent background equations
    # --------------------------------------------------------

    equation_1 = sp.factor(
        E_mixed[0, 0]
    )

    equation_2 = sp.factor(
        E_mixed[2, 2]
    )

    solutions = sp.solve(
        [
            equation_1,
            equation_2,
        ],
        (
            Lambda_symbol,
            alpha_symbol,
        ),
        dict=True,
        simplify=True,
    )

    if len(solutions) != 1:
        raise AssertionError(
            "Expected exactly one background coupling solution; "
            f"SymPy returned {len(solutions)} solutions: "
            f"{solutions}"
        )

    solution = solutions[0]

    if (
        Lambda_symbol not in solution
        or alpha_symbol not in solution
    ):
        raise AssertionError(
            "The symbolic solver did not determine both "
            "Lambda and alpha."
        )

    Lambda = sp.factor(
        solution[Lambda_symbol]
    )

    alpha = sp.factor(
        solution[alpha_symbol]
    )

    gamma = sp.factor(
        alpha * Lambda
    )

    # --------------------------------------------------------
    # 5. Substitute the derived solution into the full EOM
    # --------------------------------------------------------

    coupling_substitution = {
        Lambda_symbol: Lambda,
        alpha_symbol: alpha,
    }

    Field_equation_mixed_solution = (
        E_mixed.subs(
            coupling_substitution
        ).applyfunc(sp.simplify)
    )

    # --------------------------------------------------------
    # 6. Verification checks
    # --------------------------------------------------------

    checks = dict(
        geometry["checks"]
    )

    checks["Unique coupling solution"] = (
        len(solutions) == 1
        and Lambda_symbol in solution
        and alpha_symbol in solution
    )

    checks["Lambda = K/2"] = zero_test(
        Lambda - K / 2
    )

    checks["alpha = 3/(4K)"] = zero_test(
        alpha - sp.Rational(3, 4) / K
    )

    checks["alpha Lambda = 3/8"] = zero_test(
        gamma - sp.Rational(3, 8)
    )

    checks["First independent field equation"] = zero_test(
        equation_1.subs(coupling_substitution)
    )

    checks["Second independent field equation"] = zero_test(
        equation_2.subs(coupling_substitution)
    )

    checks["Full background field equations"] = zero_test(
        Field_equation_mixed_solution
    )

    checks["k1 + k2 = K"] = zero_test(
        k1 + k2 - K
    )

    checks["k1 - k2 = Kq"] = zero_test(
        k1 - k2 - K * q
    )

    checks["Scalar curvature = 2K"] = zero_test(
        geometry["scalar_curvature"] - 2 * K
    )

    checks["Bach tensor is traceless"] = zero_test(
        sp.trace(geometry["bach_mixed"])
    )

    # --------------------------------------------------------
    # 7. Final status
    # --------------------------------------------------------

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    result = {
        "phase": 1,
        "parameters": params,

        "Lambda_bg": Lambda,
        "alpha_bg": alpha,
        "alpha_bg_times_Lambda_bg": gamma,

        "coupling_symbols": {
            "Lambda": Lambda_symbol,
            "alpha": alpha_symbol,
        },

        "coupling_equations": [
            equation_1,
            equation_2,
        ],

        "coupling_solution": solution,
        "number_of_coupling_solutions": len(solutions),

        "Bbar_mixed_diagonal": list(
            geometry["bach_mixed"].diagonal()
        ),

        "trace_Bbar_mixed": sp.simplify(
            sp.trace(geometry["bach_mixed"])
        ),

        "field_equation_mixed_symbolic": E_mixed,

        "field_equation_mixed_solution": (
            Field_equation_mixed_solution
        ),

        "geometry": geometry,

        "checks": checks,
        "all_passed": len(failed_checks) == 0,
        "failed_checks": failed_checks,
    }

    # --------------------------------------------------------
    # 8. Optional report
    # --------------------------------------------------------

    if verbose:

        print("=" * 72)
        print(
            "PHASE 1: DERIVATION OF THE "
            "BACKGROUND EINSTEIN-WEYL SOLUTION"
        )
        print("=" * 72)

        print("\nBackground curvature parameters:")
        print(f"K  = {K}")
        print(f"q  = {q}")
        print(f"k1 = {k1}")
        print(f"k2 = {k2}")

        print("\nIndependent mixed field equations:")
        sp.pprint(sp.Eq(equation_1, 0))
        sp.pprint(sp.Eq(equation_2, 0))

        print("\nSymPy coupling solution:")
        sp.pprint(solution)

        print("\nDerived background couplings:")
        print(f"Lambda = {Lambda}")
        print(f"alpha  = {alpha}")
        print(f"gamma  = alpha * Lambda = {gamma}")

        print("\nBackground Bach tensor (mixed):")
        sp.pprint(geometry["bach_mixed"])

        print("\nFull mixed field equations after substitution:")
        sp.pprint(Field_equation_mixed_solution)

        print("\nVerification results:")

        for name, passed in checks.items():
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {name}")

        print("\nAll checks passed:", result["all_passed"])

        if failed_checks:
            print("Failed checks:", failed_checks)

    if not result["all_passed"]:
        raise AssertionError(
            "Phase 1 failed: " + ", ".join(failed_checks)
        )

    return result
