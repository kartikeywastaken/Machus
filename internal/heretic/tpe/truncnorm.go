package tpe

// Truncated normal distribution helpers, ported from
// optuna/samplers/_tpe/_truncnorm.py (Optuna 5.1, MIT licence; see NOTICE at the repository root).

import "math"

var (
	normPdfLogC     = math.Log(math.Sqrt(2 * math.Pi))
	ndtriExpApproxC = math.Sqrt(3) / math.Pi
)

func logSum(p, q float64) float64 { // np.logaddexp
	if math.IsInf(p, -1) {
		return q
	}
	if math.IsInf(q, -1) {
		return p
	}
	m := math.Max(p, q)
	return m + math.Log(math.Exp(p-m)+math.Exp(q-m))
}

func logDiff(p, q float64) float64 { return p + math.Log1p(-math.Exp(q-p)) }

func ndtrSingle(a float64) float64 {
	x := a / math.Sqrt2
	switch {
	case x < -1/math.Sqrt2:
		return 0.5 * math.Erfc(-x)
	case x < 1/math.Sqrt2:
		return 0.5 + 0.5*math.Erf(x)
	default:
		return 1.0 - 0.5*math.Erfc(x)
	}
}

func ndtr(a float64) float64 { return 0.5 + 0.5*math.Erf(a/math.Sqrt2) }

func logNdtr(a float64) float64 {
	if a > 6 {
		return -ndtrSingle(-a)
	}
	if a > -20 {
		return math.Log(ndtrSingle(a))
	}
	logLHS := -0.5*a*a - math.Log(-a) - 0.5*math.Log(2*math.Pi)
	lastTotal, rhs, numerator, denomFactor := 0.0, 1.0, 1.0, 1.0
	denomCons := 1 / (a * a)
	sign := 1.0
	for i := 1; math.Abs(lastTotal-rhs) > 2.220446049250313e-16; i++ {
		lastTotal = rhs
		sign = -sign
		denomFactor *= denomCons
		numerator *= float64(2*i - 1)
		rhs += sign * numerator * denomFactor
	}
	return logLHS + math.Log(rhs)
}

func normLogPdf(x float64) float64 { return -(x*x)/2.0 - normPdfLogC }

// logGaussMass is log of the standard normal probability mass in [a, b].
func logGaussMass(a, b float64) float64 {
	left := func(a, b float64) float64 { return logDiff(logNdtr(b), logNdtr(a)) }
	switch {
	case b <= 0:
		return left(a, b)
	case a > 0:
		return left(-b, -a)
	default:
		return math.Log1p(-ndtr(a) - ndtr(-b))
	}
}

// ndtriExp returns x with log_ndtr(x) = y (Newton's method).
func ndtriExp(y float64) float64 {
	flipped := y > -1e-2
	z := y
	if flipped {
		z = math.Log(-math.Expm1(y))
	}
	var x float64
	if z < -5 {
		x = -math.Sqrt(-2.0 * (z + normPdfLogC))
	} else {
		x = -ndtriExpApproxC * math.Log(math.Expm1(-z))
	}
	for i := 0; i < 100; i++ {
		l := logNdtr(x)
		lp := -0.5*x*x - normPdfLogC
		dx := (l - z) * math.Exp(l-lp)
		x -= dx
		if math.Abs(dx) < 1e-8*math.Abs(x) {
			break
		}
	}
	if flipped {
		x = -x
	}
	return x
}

// ppf is the inverse CDF of the standard normal truncated to [a, b].
func ppf(q, a, b float64) float64 {
	if a == b {
		return math.NaN()
	}
	if q == 0 {
		return a
	}
	if q == 1 {
		return b
	}
	logMass := logGaussMass(a, b)
	if a < 0 {
		return ndtriExp(logSum(logNdtr(a), math.Log(q)+logMass))
	}
	return -ndtriExp(logSum(logNdtr(-b), math.Log1p(-q)+logMass))
}

// truncLogPdf is the log density at x of N(loc, scale) truncated to the
// standardized interval [a, b].
func truncLogPdf(x, a, b, loc, scale float64) float64 {
	x = (x - loc) / scale
	if a == b {
		return math.NaN()
	}
	if x < a || x > b {
		return math.Inf(-1)
	}
	return normLogPdf(x) - logGaussMass(a, b) - math.Log(scale)
}
