// embedded_fsolve.cpp — fsolve (nonlinear system solver) as an embedded `.m`
// wrapper (Levenberg-Marquardt on F(x)=0 with forward-difference Jacobian).
// Parity with the reference engine fsolve is on the SOLUTION (the root).

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kFsolveMSource = R"NKM(
function [x, fval, exitflag] = fsolve(fn, x0, varargin)
  if nargin < 2
    error('numkit:fsolve:nargin', 'fsolve requires at least 2 input arguments');
  end
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:fsolve:fnType', 'fsolve: 1st argument must be a function handle');
  end
  n = numel(x0);
  if n == 0
    error('numkit:fsolve:badX0', 'fsolve: x0 must be non-empty');
  end
  isRow = (size(x0, 1) == 1);
  x = reshape(x0, n, 1);
  [x, F, nrm] = NUMKIT_fsolve_lm(fn, x, n, isRow);
  if isRow
    x = x.'; fval = F.';
  else
    fval = F;
  end
  if nrm < 1e-6
    exitflag = 1;
  else
    exitflag = 0;
  end
end

function F = NUMKIT_fsolve_eval(fn, x, n, isRow)
  if isRow
    v = fn(reshape(x, 1, n));
  else
    v = fn(reshape(x, n, 1));
  end
  F = reshape(v, numel(v), 1);
end

function [x, F, nrm] = NUMKIT_fsolve_lm(fn, x, n, isRow)
  F = NUMKIT_fsolve_eval(fn, x, n, isRow);
  m = numel(F);
  nrm = norm(F);
  lambda = 1e-2;
  sqeps = sqrt(eps);
  for iter = 1:400
    if nrm < 1e-12
      break;
    end
    J = zeros(m, n);
    for j = 1:n
      h = sqeps * max(abs(x(j)), 1);
      xp = x; xp(j) = xp(j) + h;
      Fp = NUMKIT_fsolve_eval(fn, xp, n, isRow);
      J(:, j) = (Fp - F) / h;
    end
    A = J.' * J;
    g = J.' * F;
    d = diag(A);
    accepted = false;
    dx = zeros(n, 1);
    for tries = 1:25
      H = A + lambda * diag(max(d, 1e-12));
      dx = -(H \ g);
      xn = x + dx;
      Fn = NUMKIT_fsolve_eval(fn, xn, n, isRow);
      nn = norm(Fn);
      if nn < nrm
        x = xn; F = Fn; nrm = nn;
        lambda = max(lambda * 0.4, 1e-14);
        accepted = true;
        break;
      else
        lambda = lambda * 3;
      end
    end
    if ~accepted
      break;
    end
    if norm(dx) < 1e-13 * (1 + norm(x))
      break;
    end
  end
end
)NKM";

} // namespace

void registerEmbeddedFsolve(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kFsolveMSource));
}

} // namespace numkit::optim::detail
