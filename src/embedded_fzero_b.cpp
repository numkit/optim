// embedded_fzero_b.cpp — Brent-Dekker root finder helper for fzero.

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kFzeroBMSource = R"NKM(
function [r, fr, it, fcount] = NUMKIT_fzero_brent(fn, a, b, fa, fb, tol, extra)
  fcount = 0;
  it = 0;
  if fa == 0, r = a; fr = fa; return; end
  if fb == 0, r = b; fr = fb; return; end
  if (fa < 0) == (fb < 0)
    error('numkit:fzero:noSignChange', 'fzero: f(a) and f(b) must have opposite signs (no sign change in the supplied interval)');
  end
  c = a; fc = fa; d = b - a; e = d;
  for it = 1:200
    if (fb > 0) == (fc > 0)
      c = a; fc = fa; d = b - a; e = d;
    end
    if abs(fc) < abs(fb)
      a = b; b = c; c = a;
      fa = fb; fb = fc; fc = fa;
    end
    tol1 = 2.0 * tol * max(abs(b), 1.0);
    xm = 0.5 * (c - b);
    if abs(xm) <= tol1 || fb == 0
      r = b; fr = fb; return;
    end
    if abs(e) >= tol1 && abs(fa) > abs(fb)
      s = fb / fa;
      if a == c
        p = 2.0 * xm * s; q = 1.0 - s;
      else
        q = fa / fc; rr = fb / fc;
        p = s * (2.0 * xm * q * (q - rr) - (b - a) * (rr - 1.0));
        q = (q - 1.0) * (rr - 1.0) * (s - 1.0);
      end
      if p > 0, q = -q; else, p = -p; end
      if 2.0 * p < 3.0 * xm * q - abs(tol1 * q) && p < abs(0.5 * e * q)
        e = d; d = p / q;
      else
        d = xm; e = d;
      end
    else
      d = xm; e = d;
    end
    a = b; fa = fb;
    if abs(d) > tol1
      b = b + d;
    elseif b > c
      b = b - tol1;
    else
      b = b + tol1;
    end
    fb = NUMKIT_fz_eval(fn, b, extra);
    fcount = fcount + 1;
  end
  error('numkit:fzero:noConverge', 'fzero: failed to converge within iteration limit');
end
)NKM";

} // namespace

void registerEmbeddedFzeroB(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kFzeroBMSource));
}

} // namespace numkit::optim::detail
