// embedded_lsqnonlin.cpp — lsqnonlin / lsqcurvefit as embedded `.m` wrappers.

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kLsqnonlinMSource = R"NKM(
function [p, resnorm, residual, exitflag] = lsqnonlin(fn, p0, lb, ub, varargin)
  if nargin < 2
    error('numkit:lsqnonlin:nargin', 'lsqnonlin requires at least 2 input arguments');
  end
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:lsqnonlin:fnType', 'lsqnonlin: 1st argument must be a function handle');
  end
  if (nargin >= 3 && ~isempty(lb)) || (nargin >= 4 && ~isempty(ub))
    error('numkit:lsqnonlin:bounds', 'lsqnonlin: bound constraints (lb/ub) are not yet supported');
  end
  n = numel(p0);
  if n == 0
    error('numkit:lsqnonlin:badP0', 'lsqnonlin: p0 must be non-empty');
  end
  isRow = (size(p0, 1) == 1);
  x = reshape(p0, n, 1);
  [x, F] = NUMKIT_lsq_lm(fn, x, n, isRow);
  if isRow
    p = x.';
  else
    p = x;
  end
  residual = F;
  resnorm = F.' * F;
  exitflag = 1;
end

function [p, resnorm, residual, exitflag] = lsqcurvefit(fn, p0, xdata, ydata, lb, ub, varargin)
  if nargin < 4
    error('numkit:lsqcurvefit:nargin', 'lsqcurvefit requires at least 4 input arguments');
  end
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:lsqcurvefit:fnType', 'lsqcurvefit: 1st argument must be a function handle');
  end
  if (nargin >= 5 && ~isempty(lb)) || (nargin >= 6 && ~isempty(ub))
    error('numkit:lsqcurvefit:bounds', 'lsqcurvefit: bound constraints (lb/ub) are not yet supported');
  end
  yc = reshape(ydata, numel(ydata), 1);
  resfn = @(p) reshape(fn(p, xdata), numel(yc), 1) - yc;
  [p, resnorm, residual, exitflag] = lsqnonlin(resfn, p0);
end

function F = NUMKIT_lsq_eval(fn, x, n, isRow)
  if isRow
    v = fn(reshape(x, 1, n));
  else
    v = fn(reshape(x, n, 1));
  end
  F = reshape(v, numel(v), 1);
end

function [x, F] = NUMKIT_lsq_lm(fn, x, n, isRow)
  F = NUMKIT_lsq_eval(fn, x, n, isRow);
  m = numel(F);
  nrm2 = F.' * F;
  lambda = 1e-3;
  hstep = eps^(1/3);
  for iter = 1:400
    J = zeros(m, n);
    for j = 1:n
      h = hstep * max(abs(x(j)), 1);
      xp = x; xp(j) = xp(j) + h;
      xm = x; xm(j) = xm(j) - h;
      Fp = NUMKIT_lsq_eval(fn, xp, n, isRow);
      Fm = NUMKIT_lsq_eval(fn, xm, n, isRow);
      J(:, j) = (Fp - Fm) / (2 * h);
    end
    A = J.' * J;
    g = J.' * F;
    if norm(g, inf) <= 1e-12 * (1 + sqrt(nrm2))
      break;
    end
    d = diag(A);
    accepted = false;
    dx = zeros(n, 1);
    for tries = 1:30
      H = A + lambda * diag(max(d, 1e-12));
      dx = -(H \ g);
      if any(~isfinite(dx))
        lambda = lambda * 10;
        continue;
      end
      xn = x + dx;
      Fn = NUMKIT_lsq_eval(fn, xn, n, isRow);
      nn2 = Fn.' * Fn;
      if isfinite(nn2) && nn2 < nrm2
        x = xn; F = Fn; nrm2 = nn2;
        lambda = max(lambda * 0.3, 1e-15);
        accepted = true;
        break;
      else
        lambda = lambda * 5;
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

void registerEmbeddedLsqnonlin(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kLsqnonlinMSource));
}

} // namespace numkit::optim::detail
