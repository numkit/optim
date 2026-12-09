// embedded_fmincon_b.cpp — SQP inner loop for fmincon.

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kFminconBMSource = R"NKM(
function [x, fx] = NUMKIT_fc_sqp(fn, x, n, isRow, A, b, Aeq, beq, lb, ub, nonlcon)
  B = eye(n);
  fx = NUMKIT_fc_obj(fn, x, n, isRow);
  g = NUMKIT_fc_grad(fn, x, n, isRow);
  hasNL = ~isempty(nonlcon);
  mu = 100;
  bc = reshape(b, numel(b), 1);
  bec = reshape(beq, numel(beq), 1);
  for iter = 1:200
    if hasNL
      [cv, ev, Jc, Jceq] = NUMKIT_fc_nljac(nonlcon, x, n, isRow);
    else
      cv = zeros(0, 1); ev = zeros(0, 1); Jc = zeros(0, n); Jceq = zeros(0, n);
    end
    if ~isempty(A)
      Ad = [A; Jc]; bd = [bc - A*x; -cv];
    else
      Ad = Jc; bd = -cv;
    end
    if ~isempty(Aeq)
      Aed = [Aeq; Jceq]; bed = [bec - Aeq*x; -ev];
    else
      Aed = Jceq; bed = -ev;
    end
    if ~isempty(lb), lbd = reshape(lb, n, 1) - x; else, lbd = []; end
    if ~isempty(ub), ubd = reshape(ub, n, 1) - x; else, ubd = []; end
    d = quadprog(B, g, Ad, bd, Aed, bed, lbd, ubd);
    nd = norm(d);
    if nd < 1e-10
      break;
    end
    m0 = NUMKIT_fc_merit(fn, x, n, isRow, nonlcon, mu);
    alpha = 1; xn = x + d;
    for ls = 1:40
      xn = x + alpha * d;
      if NUMKIT_fc_merit(fn, xn, n, isRow, nonlcon, mu) < m0
        break;
      end
      alpha = alpha * 0.5;
    end
    gn = NUMKIT_fc_grad(fn, xn, n, isRow);
    s = alpha * d; y = gn - g;
    sBs = s.' * (B * s);
    if (s.' * y) > 1e-12 && sBs > 1e-12
      Bs = B * s;
      B = B - (Bs * Bs.') / sBs + (y * y.') / (s.' * y);
    end
    x = xn; fx = NUMKIT_fc_obj(fn, x, n, isRow); g = gn;
    if alpha * nd < 1e-10
      break;
    end
  end
end
)NKM";

} // namespace

void registerEmbeddedFminconB(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kFminconBMSource));
}

} // namespace numkit::optim::detail
